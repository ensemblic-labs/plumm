# Hamiltonian replica exchange

`ReplicaExchange` runs Hamiltonian replica exchange (HREX) between N
replicas, as GROMACS `mdrun -replex` with PLUMED (and `-hrex`). Every replica
may carry its own PLUMED-like PLUMM biases, and the Hamiltonians may differ in
any other way too.

```python
from plumm import HarmonicRestraint, Metadynamics, OPES, ReplicaExchange

simulations, biases = [], []
for r in range(4):
    system = build_system(r)                               # any per-replica forces or parameters
    HarmonicRestraint(system, phi, centers[r], 20)         # static PLUMM forces: part of the System
    bias = (None if r == 0 else
            Metadynamics(system, [phi], height=1.2, pace=500, bias_factor=6, bias_backend="device") if r == 1 else
            OPES(system, [phi, psi], barrier=30, pace=500, bias_backend="device"))
    simulations.append(make_simulation(system, seed=r))    # same temperature, step size and particles
    biases.append(bias)
with ReplicaExchange(simulations, biases, temperature=300, exchange_interval=1000, seed=1,
                     output_dir="outputs/hrex") as hrex:
    hrex.step(1_000_000)
    print(hrex.acceptance, hrex.mean_probability)
```

## What a replica is

- **Each replica.** A replica is one OpenMM `Simulation` with its own System.
  Its Hamiltonian is everything in that System: force-field parameters,
  extra forces, and PLUMM restraints and walls, which are ordinary forces.
- **Driving bias.** Each replica can also have at most one bias that drives
  its integration (`biases[i]`): `OPES`, `OPESExplore`, `Metadynamics`,
  `ExtendedABF` or `MovingRestraint`, built on that replica's System. Use None
  for plain `Simulation.step`.
- **Biases stay put.** A bias belongs to its replica's Hamiltonian and stays
  with it, as a PLUMED input file (`plumed.N.dat`) does. Configurations move
  between replicas.
- **Shared settings.** The replicas share the temperature, the particles and
  the step count. Integrators that have a temperature must use the
  replica-exchange one.

## Exchanges

Exchanges follow GROMACS's neighbour scheme:

- **Pairs.** At every multiple of `exchange_interval` after step 0, the pairs
  (i−1, i) with i mod 2 = (step/`exchange_interval`) mod 2 are attempted.
  Even and odd pairs therefore alternate.
- **Cross-energies.** Each replica's full potential energy, biases included,
  is evaluated at its partner's coordinates and box. The replica's
  coordinates are then restored exactly, so rejected attempts do not perturb
  any trajectory.

  Δ = β[U_a(x_b) − U_a(x_a) + U_b(x_a) − U_b(x_b)]

- **Acceptance.** Always if Δ ≤ 0, otherwise with probability e^−Δ (0 beyond
  Δ = 100, as GROMACS). The uniform deviate comes from a counter-based
  generator keyed by `seed`, the attempt and the pair, so runs are
  chunk-invariant and restart exactly.
- **Order within an exchange step (`bias_order`).** When a bias updates on
  an exchange step, each `Metadynamics` and `OPES` replica makes that step's
  deposition and report at its own, pre-exchange configuration; only then do
  the configurations move. Which bias each term of Δ sees depends on
  `bias_order`:
  - `"consistent"` (default): all four terms use each bias before the
    update, so Δ is the Metropolis ratio of one joint distribution.
  - `"plumed"`: as GROMACS + PLUMED. PLUMED's `GREX` takes U_a(x_a) from the
    bias cached in `calc`, before the update, and U_a(x_b) from a
    recalculation after it. A new hill at x_a therefore counts only in the
    partner term, which raises Δ by V_hill(x_b) ≥ 0, most when the two
    configurations are close. It is not a ratio of one distribution; use it
    to reproduce GROMACS + PLUMED exchange statistics.
  - `ExtendedABF` and `MovingRestraint` process their step before the
    attempt in either order. This has not been validated against PLUMED.
  - GROMACS also swaps the state after that step's update, x(n+1) and
    v(n+½), while Δ was computed at x(n). PLUMM swaps the configuration it
    evaluated.
- **Accepted pairs** swap positions, velocities and box vectors. Each
  integrator keeps its own random-number state.

Between attempts the replicas integrate in threads. Replicas on one GPU take
turns, and replicas on different GPUs run concurrently (`concurrent`, as for
[multiple walkers](walkers.md#throughput)). Alternatively, each replica can
run in its own process (below).

## Replicas in worker processes

```python
from functools import partial

def build(index, settings):          # module level, so that it pickles
    system = ...                     # replica index's Hamiltonian
    bias = ...                       # or no bias: return just the Simulation
    return simulation, bias

hrex = ReplicaExchange.in_processes(partial(build, settings=...), 8, temperature=300, exchange_interval=1000,
                                    output_dir="outputs/hrex")
hrex.step(1_000_000)
hrex.close()
```

- **Construction.** `in_processes` starts one worker process per replica
  (spawned). Each worker builds its Simulation and bias with `build(index)`
  and integrates it.
- **Coordination.** The main process attempts the exchanges with the same
  code. It sends coordinates to a worker, which evaluates its energy at them
  and restores its own.
- **Concurrency.** All workers integrate concurrently between attempts. On one
  GPU, the CUDA Multi-Process Service (MPS) lets their kernels overlap, since
  each process is one MPS client. Without MPS the GPU time-slices between
  processes.
- **Results.** The results are those of the in-process backend: identical
  bit for bit on CUDA with deterministic forces. Each worker writes its own
  bias outputs and checkpoints.
- **Reference platform.** On the Reference platform, workers have separate
  random-number streams. Runs there are chunk-invariant and restart exactly,
  which in-process Reference replicas are not.
- **Errors.** A failure in a worker is raised in the main process, with the
  worker's traceback.

## Recommended GPU workflow: MPI and MPS

For CUDA replica exchange, use concurrent MPI ranks with CUDA MPS as the
default starting point. Launch one rank per replica and bind each rank to one
CPU core. Start MPS on the GPU host before `mpirun`; `hrex.py` stands for a
script that builds this rank's replica and runs it (`MPIReplicaExchange`, or
`plumm.production.run` around it, see [checking a run](reliability.md#the-production-loop)):

```bash
mkdir -p /tmp/nvidia-mps /tmp/nvidia-mps-log
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps
export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log
nvidia-cuda-mps-control -d

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mpirun -np 8 --oversubscribe --map-by slot:PE=1 --bind-to core python hrex.py
```

`--oversubscribe` allows Open MPI to start all ranks when its slot count is
underreported; give the job at least one vCPU per replica and bind ranks to
distinct cores. When running in containers, the MPS pipe and log directories
must be mounted into every rank's container with matching permissions. Install
Open MPI and `mpi4py` in the environment used by the runner.

### Measured example

On one G2 `g2-standard-16` VM (one L4 GPU, driver 595.99.02), PLUMM ran the
same Chignolin OneOPES input in both modes. Each run advanced 8 replicas by
0.4 ns each (200,000 steps per replica), exchanged every 10,000
steps and restricted the container to vCPUs 0–7. The MPI run used 8 ranks,
one per replica, with CUDA MPS active.

| Mode | Time | Per-replica throughput | Aggregate throughput |
| --- | ---: | ---: | ---: |
| Sequential/threaded `ReplicaExchange` | 499.09 s | 69.25 ns/day | 553.97 ns/day |
| MPI + CUDA MPS | 194.97 s | 177.26 ns/day | 1,418.07 ns/day |

Aggregate throughput is `8 × 0.4 ns / elapsed time`. MPI + MPS delivered
**2.56× the aggregate throughput** in this paired run. Both modes completed
200,000 steps per replica, attempted each neighboring pair 10 times, and
exited successfully. The MPI run's Open MPI output warned that memory binding
failed; ranks were nevertheless bound to distinct CPU cores L0–L7.

`MPIReplicaExchange` runs the in-process exchange code, so each replica's state
is broadcast and the cross energies are evaluated one rank at a time. This is a
single paired run, an example rather than a performance guarantee for every
system.

### Checkpoint, restart and extension

`MPIReplicaExchange` is a collective sampler: construct one local Simulation
and bias per rank, then call its methods on every rank with identical arguments.
It reuses the existing exchange criterion and accepts either bias update order.

```python
from plumm import MPIReplicaExchange
from mpi4py import MPI

# Fresh run: construct simulation and bias on this rank first.
with MPIReplicaExchange(simulation, bias, temperature=300, exchange_interval=1000,
                        seed=42, output_dir=directory) as sampler:
    sampler.step(100_000)
    sampler.save_bundle(directory)
```

To restart, call `MPIReplicaExchange.restore_outputs(directory, MPI.COMM_WORLD)`
**before constructing output reporters**, construct the same simulation and
bias with append reporters, then collectively call `load_checkpoint()` with
`checkpoint/replica-N.zip` for every rank and `checkpoint/exchange.zip`.
Continue with `step(additional_steps)` and save another bundle. Alternatively,
provide a factory that returns `(simulation, bias)` and accepts `append=True`:

```python
with MPIReplicaExchange.from_storage(build, directory, temperature=300,
                                     exchange_interval=1000, seed=42) as sampler:
    sampler.extend(100_000)  # additional steps, then checkpoint automatically
```

Install the Python MPI dependency with `pip install --no-build-isolation -e '.[mpi]'`
and use a matching MPI launcher/runtime. mpi4py must load the library of the
`mpirun` that launches it: the PyPI wheel looks for `libmpi.so.12`/`.40`, which a
system MPICH (`libmpich.so.12`) does not provide, so install `mpich` and
`mpi4py` together from conda-forge instead (the Docker image does). Check with
`mpirun -np 2 python -c "from mpi4py import MPI; print(MPI.COMM_WORLD.rank)"`.

Checkpoints are saved after completed exchange rounds, periodically and at the final target. Every
rank saves its OpenMM context and complete PLUMM bias state. Rank zero saves
exchange assignments, counters, seed, step and output lengths. A new checkpoint
generation replaces the previous one only after all replicas have saved.
Restart rolls logs back to that complete generation, discarding later output.
All ranks need access to the same filesystem and the same replica count.

Restarting a constant-pressure (barostat) run rebuilds the OpenMM Context from the checkpoint's positions,
velocities, box, step, time and parameters (`_restore.py`). OpenMM's CUDA MonteCarloBarostat crashes (a segmentation
fault, or NaN coordinates) after loading the binary checkpoint of a long run, whose atom order has changed. The
restored state, box and biases are exact, but the Langevin noise
continues from a seed derived from the checkpoint step, so an NPT restart is not bitwise identical to an uninterrupted
run. Systems without a barostat keep the exact binary restore.

This follows the sampler-level persistence pattern of OpenMMTools, with
PLUMM's ZIP/context checkpoints rather than NetCDF portable sampler states.
Binary OpenMM checkpoints require compatible hardware and OpenMM versions, so
a restart is not portable across GPU models.

`tests/test_mpi.py` runs two-rank jobs under `mpirun` (alanine dipeptide on the
Reference platform, OPES on a different torsion per replica). With Verlet dynamics
an MPI run writes byte-identical EXCHANGES, REPLICA_INDEX and KERNELS files and
ends at the same coordinates as the in-process `ReplicaExchange`. With Langevin
dynamics, a fresh process restored from `save_bundle()` reproduces the
uninterrupted run exactly and rolls back output written after the checkpoint.
A run without `output_dir` keeps its collectives in step. The tests skip when
`mpirun` cannot load mpi4py; `PLUMM_TEST_MPI=1` makes that a failure. The
same restart check passed on CUDA (two ranks, device OPES, deterministic forces).

## Python threads and worker processes

This compares the in-process threads
with Python worker processes, with and without the MPS daemon. This is the
`ReplicaExchange.in_processes` backend, not the MPI runner above. Without MPS,
the clients point at an empty `CUDA_MPS_PIPE_DIRECTORY`.

- **System.** Alanine dipeptide in water, on a GTX 1650 Ti Max-Q (CUDA,
  mixed precision).
- **Biases.** Every replica carries device OPES on (φ, ψ) and its own
  restraint on φ.
- **Run.** Exchanges every 1000 steps, 20,000 timed steps after a 2,000-step
  warm-up. The table gives the median of 2 repeats.

Aggregate ns/day:

| Replicas | Threads | Processes, MPS | Processes, no MPS |
| ---: | ---: | ---: | ---: |
| 2 | 1361 | 1303 | 1266 |
| 4 | 1357 | 1311 | 1096 |
| 8 | 1354 | 1293 | 889 |

- **Threads were fastest for this small system.** Aggregate throughput stays
  flat from 2 to 8 replicas, so taking turns in one process costs nothing.
  MPS concurrency gains nothing either, which suggests one replica of this
  workload already keeps the GPU busy.
- **Python worker processes with MPS** were about 4% slower than threads in
  this benchmark. These results do not measure the MPI backend above.
- **Processes without MPS** lose throughput as the replica count grows (−35%
  at 8), because the GPU time-slices between their contexts.
- **Choose by workload.** For CUDA HREX, start with the MPI + MPS workflow
  above. The Python thread and worker-process paths remain useful on CPU or
  Reference and for small CUDA workloads; measure aggregate throughput if
  changing the execution mode.

### What exchanges cost

This compares 4 replicas run
through `ReplicaExchange` (threads) with and without exchanges, and with 4
independent Simulations in their own processes under MPS. The biased cases
carry device OPES on one CV each (φ, ψ, φ, ψ) and no restraint. Exchanges are
every 1000 steps; 20,000 timed steps after 2,000 warm-up, median of 3 repeats.
The unbiased replicas share one Hamiltonian, so every attempt swaps.

Aggregate ns/day:

| Case | ns/day |
| --- | ---: |
| `ReplicaExchange`, no exchange, unbiased | 1894 |
| `ReplicaExchange`, exchanges, unbiased | 1876 |
| `ReplicaExchange`, no exchange, OPES | 1781 |
| `ReplicaExchange`, exchanges, OPES | 1765 |
| Independent processes (MPS), unbiased | 821 |
| Independent processes (MPS), OPES | 783 |

- **Exchanges cost about 1%.** The attempts themselves (state reads, cross
  energies, swaps) took 0.19 s of an 8.4 s run.
- **Turns end with a blocking download.** `Simulation.step` returns once its
  kernels are queued, so without a synchronisation the next replica's Context
  would start while the previous one still runs, and the GPU would time-slice
  between them (13% slower with turns of 1000 steps, about half with 100-step
  turns, in plain OpenMM). Each turn on a shared device therefore ends with a
  positions download, which blocks (an empty `getState` does not). Multiple
  walkers take turns the same way.
- **Independent processes under MPS are slow here.** Two plain OpenMM
  processes run at about 810 ns/day aggregate under MPS and 1850 without it,
  against 1912 for one Simulation alone. With PLUMM's OPES the two are about
  equal (1276 and 1231 for 2 replicas through `in_processes`). The cause is
  not known; the processes rows are an MPS result, not a general baseline.

## Outputs and checkpoints

- **`EXCHANGES`** has one row per attempted pair: time, step, the two
  replicas, Δ (kT), the acceptance probability, and whether it was accepted.
- **`REPLICA_INDEX`** records, after each attempt, which configuration (by
  starting replica) is in each replica. This is GROMACS demux's
  `replica_index.xvg`.
- **Per-replica trajectories (`{rank}/trajectory.xtc`).** When `output_dir` is
  set, `ReplicaExchange`, `MPIReplicaExchange`, and `plumm.production.run`
  write a GROMACS `.xtc` trajectory for every replica in
  `output_dir/{rank}/trajectory.xtc` by default, matching GROMACS + PLUMED
  `-hrex`. Frames are recorded at step 0 and every `trajectory_interval` steps
  (default: `exchange_interval`). Any positive integer is accepted; frames at
  multiples of `exchange_interval` are recorded after any exchange at that
  step so their timestamps and steps align with the post-swap permutation in
  `REPLICA_INDEX`, while non-multiple strides also record intermediate frames
  between exchanges that have no corresponding `REPLICA_INDEX` row. Choose a
  multiple of `exchange_interval` when demultiplexing trajectories against
  `REPLICA_INDEX`, or pass `0`/`False` to disable trajectory output. When
  `trajectory_interval` is omitted, replicas that already carry an OpenMM
  `XTCReporter` or `DCDReporter` keep their own reporter without duplication.
  In `MPIReplicaExchange`, every rank's `trajectory.xtc` is automatically
  registered with `save_bundle` and rolled back on restore.
- **Statistics.** `acceptance` and `mean_probability` give the per-pair
  accepted fraction and the mean acceptance probability (GROMACS's "average
  probabilities").
- **Checkpoints.** `save_checkpoint(paths, path)` writes each replica's
  checkpoint (its bias's, or the Simulation's) and the exchange state,
  recording SHA-256 digests of the exchange tables and any PLUMM-managed
  `{rank}/trajectory.xtc` files. `load_checkpoint` restores fresh replicas,
  failing loudly if `trajectory_interval`, the trajectory file set, or any
  table or trajectory digest does not match the checkpoint (pass
  `trajectory_interval=0` when resuming a checkpoint saved without
  PLUMM-managed trajectories).

## Limits

- **Hamiltonian exchange only.** All replicas share one temperature, so
  temperature replica exchange is not supported.
- **One machine.** The general API runs replicas as threads or Python worker
  processes on one machine. The MPI sampler requires shared checkpoint storage; the validated deployment
  is a single node with one GPU shared through MPS.
- **One driving bias per replica.** This is the same PLUMM restriction as
  without exchange; static restraints and walls can be added freely.

## Validation

### Exchange criterion against GROMACS + PLUMED

`tests/test_replica_exchange_gromacs.py` (with `PLUMM_TEST_GROMACS=1`)
compares against GROMACS 2024.3 patched with
PLUMED 2.10.1 (`scripts/build/build_gromacs_plumed_hrex.sh`).

- **System.** Alanine dipeptide in TIP3P water (amber99sb-ildn), built with
  GROMACS tools. OpenMM reads the same topologies through `GromacsTopFile`,
  with GROMACS's Ewald β and PME grid.
- **Four replicas, each with a different Hamiltonian:**
  - its own topology, with an extra φ dihedral term k_r(1 + cos φ) for
    k_r = 0, 4, 8, 12 kJ/mol;
  - its own `plumed.dat`: a `RESTRAINT` on φ at −1.4, −0.9, −0.4 or 0.1 rad
    (κ = 20), and `UPPER_WALLS` on ψ.

  PLUMM reproduces these with the same topology files, `HarmonicRestraint`
  and `UpperWall`.
- **Procedure.** GROMACS runs `mdrun -multidir -replex 200 -hrex` and writes
  full-precision frames at every attempt. For every attempt in GROMACS's
  logs, all replicas' frames at that step are loaded into PLUMM's
  `ReplicaExchange`, which computes Δ with its own code.

Result, from a 40 ps run with 99 attempts, giving 149 pair
attempts and 298 logged values:

| Measure | Value |
| --- | ---: |
| Δ range | −6.33 to 9.61 kT |
| Max \|Δ_PLUMM − Δ_GROMACS\| | 0.0016 kT |
| RMS difference | 0.0005 kT |
| Max difference in acceptance probability | 0.0014 |

GROMACS prints Δ (`dE_Term`) to 4 significant digits, from mixed-precision
energies, so the agreement is at its printed precision.

**PLUMED's GROMACS 2024.3 patch.** `-hrex` evaluates the partner's
coordinates using the previous step's workload flags (`md.cpp`: the extra
`do_force` comes before `setupStepWorkload`).

- **Symptom.** Unless the previous step also computed energies and searched
  for neighbours, the cached U(x_partner) is 0 or is computed on a stale pair
  list. The logged Δ is then about 2·|E_pot|/kT, or arbitrary, and no
  exchange is ever accepted.
- **Workaround.** The reference runs with `nstcalcenergy = 1` and
  `nstlist = 1`. PLUMED 2.10 has `-hrex` only for GROMACS ≤ 2024.3.

### Bias exchange against GROMACS + PLUMED

A bias-exchange run in both engines:

- **System.** The same alanine-dipeptide system and topology on every
  replica, each with its own `plumed.dat`:
  - replica 0 unbiased;
  - replica 1 with `METAD` on φ, replica 2 with `METAD` on ψ (σ 0.35,
    height 1.2 kJ/mol, pace 500, bias factor 6);
  - replica 3 with `OPES_METAD` on (φ, ψ) (σ 0.15, barrier 30 kJ/mol).
- **Exchanges** every 1000 steps. Each run is 2 ns, and the first 200 ps are
  discarded from the statistics.
- **GROMACS** runs `mdrun -multidir -replex 1000` (Δ is PLUMED's `dplumed`)
  with the `sd` integrator, in two sets: one with `ld-seed` shared across the
  four replicas (identical SD noise), one with a seed per replica. PLUMM runs `Metadynamics` and `OPES` on CUDA with
  `LangevinMiddleIntegrator`. Both use friction 1/ps and h-bond constraints.

Result, 8 independent runs per set, mean ± s.e.m.:

| Measure | GROMACS, shared seed | GROMACS, reseeded | PLUMM `consistent` | PLUMM `plumed` | PLUMM `plumed`, swap x(n+1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean acceptance probability, pair 0–1 | 0.501 ± 0.006 | 0.509 ± 0.006 | 0.528 ± 0.007 | 0.507 ± 0.008 | 0.507 ± 0.007 |
| Mean acceptance probability, pair 1–2 | 0.297 ± 0.006 | 0.306 ± 0.004 | 0.324 ± 0.004 | 0.323 ± 0.006 | 0.311 ± 0.005 |
| Mean acceptance probability, pair 2–3 | 0.344 ± 0.005 | 0.344 ± 0.006 | 0.343 ± 0.006 | 0.334 ± 0.004 | 0.331 ± 0.010 |
| Replica 0: ΔF = F(φ ≥ 0) − F(φ < 0), kJ/mol | 8.16 ± 0.29 | 7.73 ± 0.35 | 7.93 ± 0.60 | 8.04 ± 0.31 | 8.96 ± 0.50 |

The last column, an experiment outside PLUMM's API, also swaps as GROMACS does: Δ at x(n), then every
replica takes one more step and accepted pairs swap x(n+1) and v(n+1).

- **What agrees.**
  - Replica 0's ΔF agrees in every set.
  - Each replica's sampling agrees to 1–2% in absolute terms (fractions with
    φ ≥ 0 and in the β basin).
  - Bias growth agrees (hill heights and OPES weights over time).
  - Without exchange (24 independent METAD-on-φ walkers per
    engine), the mean bias at the walker's own configuration is 14.469 ±
    0.019 kT in PLUMM and 14.436 ± 0.018 kT in GROMACS, P(φ ≥ 0) is 0.265 in
    both, and the final profiles agree to 0.16 kT. The engines' sampling
    under metadynamics agrees.
- **Recomputed Δ.** Recomputing each engine's logged Δ from its own HILLS and
  frames:
  - GROMACS `dplumed` (pair 0–1, 4000 attempts per set) is reproduced only
    with the `plumed` order: largest residual 0.046 kT, against 0.46 kT with
    the hill at that step left out of both terms.
  - PLUMM reproduces its own Δ in either order (−0.005 ± 0.015 kT for
    `consistent`; largest residual 0.015 kT for `plumed`).
- **The order explains pair 0–1.** With `bias_order="plumed"` PLUMM's pair
  0–1 acceptance drops from 0.528 to 0.507, matching GROMACS. The shared
  seed changed GROMACS's acceptances by under 0.01.
- **With both GROMACS conventions, everything agrees within error.** Pair
  1–2 is then 0.005 ± 0.006 above GROMACS and pair 2–3 0.013 ± 0.012 below;
  replica 0's ΔF is 1.2 ± 0.6 kJ/mol above the reseeded GROMACS set (2.0
  s.e.m.; 1.0 ± 0.55 against both GROMACS sets pooled). The swap of x(n+1)
  itself moved pair 1–2 by 0.012 ± 0.008, not significant on its own, so it
  is not established as a cause; PLUMM swaps the configuration it evaluated.
- **Deposition order.** PLUMM evaluates an attempt before the deposition due
  at that step, as PLUMED does; depositing first would raise the OPES pair's
  acceptance to 0.55.

### Engine tests

`tests/test_replica_exchange.py`:

- **Criterion.** With static positions, every logged Δ, probability and
  decision is recomputed from independent Contexts, and the configurations
  follow the logged permutation.
- **Chunking and checkpoints.** Runs split into chunks, and runs restored
  from checkpoints, are bit-identical on CUDA, including an OPES-biased
  replica's KERNELS and COLVAR.
- **Rejected attempts.** Evaluating cross-energies leaves the trajectories
  unchanged.
- **Sampling.** A 20 kJ/mol double well, exchanged with replicas of lower
  barriers, samples the analytic r²·e^−U/kT distribution in the full-barrier
  replica.
- **Worker processes.** They reproduce the in-process run bit for bit on CUDA,
  including OPES's KERNELS, and are chunk-invariant and restart-exact on
  Reference. Worker errors are reported with their traceback.

MPI checkpoint bundles retain the current and previous completed generation on the shared filesystem. Before publication, the sampler verifies the manifest, archive CRCs, required payloads, and matching exchange/replica/bias steps, and syncs checkpoint and output data to disk. On restart it validates the current generation and falls back to the previous one if necessary, before truncating outputs. This protects against interrupted writes and a damaged latest generation; both copies reside on the same filesystem, so storage loss still requires an independent backup. The fallback can lose up to one additional checkpoint interval.

Bundles record bias writers, exchange logs, and reporter files exposed through `path`, `file`, `_out` or (OpenMM's XTCReporter) `_fileName`. Call `sampler.register_output(path)` for other custom outputs before checkpointing. Only outputs below the bundle directory are recorded; files elsewhere are left as they are. Restart truncates recorded outputs and preserves unregistered files, including analysis and notes created after checkpointing. Structural validation does not guarantee that OpenMM can load an opaque binary context checkpoint on different hardware or with a different system.
