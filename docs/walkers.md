# Multiple walkers

Several simulations ("walkers") build one bias together. This is PLUMED's
`WALKERS_MPI`, for `OPES_METAD`, `OPES_METAD_EXPLORE` and `METAD`. Each walker
explores from its own starting structure and random seed, and every deposition
adds every walker's kernel or hill to the shared bias.

```python
from plumm import MultipleWalkers, OPES

biases, simulations = [], []
for w in range(4):
    system = build_system()                      # one System per walker
    biases.append(OPES(system, make_variables(), barrier=50, pace=500, sigma_min=[0.05, 0.05],
                       bias_backend="device", output_dir=f"outputs/walkers/walker{w}"))
    simulations.append(make_simulation(system, seed=w))  # same step size, any start
with MultipleWalkers(biases) as walkers:
    walkers.step(simulations, 1_000_000)         # every walker advances 1,000,000 steps
    walkers.save_checkpoint(simulations, [f"restart{w}.zip" for w in range(4)])
```

- **Setup:** build one identically configured bias per walker, each on its own
  `System`, and group them before the first step. The walkers may differ in
  starting structure, seed and platform, but must share the step size, since
  depositions are scheduled by step and time.
- **Stepping:** `walkers.step(simulations, n)` advances every walker by `n`
  steps, in one thread per walker. Splitting a run into chunks of any length
  gives the same result, as for a single bias.
- **Scheduling:**
  - Walkers on different GPUs integrate concurrently, since OpenMM releases
    the GIL.
  - Walkers that share a GPU (the same platform and `DeviceIndex`), or the CPU
    platform, take turns in walker order. OpenMM Contexts on one GPU do not
    run concurrently, so competing threads only spend CPU time; see
    [throughput](#throughput).
  - `concurrent=True` runs every walker concurrently anyway, and
    `concurrent=False` makes all of them take turns.
- **Errors:** if a walker raises (for example, its CV leaves the grid), the
  others stop at their next deposition. `step` then raises that walker's
  error, and the group refuses further steps.
- **Control:** `freeze()` and `unfreeze()` act on all walkers, and `close()`
  closes all of them.

## What is shared

At each deposition every walker computes its contribution from its own CVs
and its own copy of the bias. The walkers then exchange these, PLUMED's
`Allgather`, and every walker adds all of them in walker order. The copies of
the bias therefore stay identical, bit for bit on a deterministic platform.

- **METAD.** Each walker's hill height comes from the bias at its own CV
  (well-tempered), and every walker adds all the hills.
- **OPES_METAD.**
  - The walkers' weights `exp(V/kT)` are summed first. The effective sample
    size that shrinks the bandwidths therefore counts every walker, as does
    `rct = kT log(Σw/counter)`, whose counter grows by the number of walkers.
  - Each walker's kernel then uses its own bandwidth. With
    `sigma_mode="adaptive"`, each walker keeps its own fluctuation estimate
    and its own initial `sigma0`, as in PLUMED.
  - The kernels are compressed into the shared set one after another, and
    the normalisation `Zed` and the probability grid are updated once, from
    the kernels all of them removed and added.
- **OPES_METAD_EXPLORE.** The same, with the counter (one per walker per
  deposition) as the KDE normalisation and sample size.

With `bias_backend="device"`, that batch runs in the compiled plugin
(`CVBiasForce.depositKernels`): every walker's Context adds the batch to its
device kernel set and density. An OPES walker inside an excluded region
contributes no kernel at that deposition; PLUMED leaves this case undefined.

## Outputs, checkpoints and analysis

- **Outputs.** Give each walker its own `output_dir`. Only walker 0 writes
  `KERNELS` or `HILLS` (every walker's kernel or hill, in walker order) and
  `DeltaF`; these are what PLUMED writes. Every walker writes its own
  `COLVAR`, the equivalent of PLUMED's `COLVAR.0`, `COLVAR.1`, …
- **Checkpoints.** `save_checkpoint(simulations, paths)` writes one standard
  PLUMM checkpoint per walker, and `load_checkpoint` restores them into a
  fresh group of the same size. A checkpoint records its walker's rank and the
  group size, so it restores only into that walker.
- **Reweighting.** All walkers' samples carry the same bias, so their COLVARs
  can be pooled: discard each walker's transient, then reweight every row with
  `exp(V/kT)` (for example with `TrajectoryReweighting` on the concatenation).

## Limits

- **Deposition on the device.** `deposition="device"`, which `backend="device"`
  implies, is not supported. It deposits inside each Context without stopping,
  but every deposition needs the other walkers' contributions. Use
  `bias_backend="device"` (and `sigma_tracker="device"` with adaptive sigma);
  Python then stops each walker at every `pace` to exchange.
- **One process.** The walkers run as threads in one Python process, on any
  GPUs that process can see. There is no MPI or file-based exchange
  (`WALKERS_DIR`), so walkers cannot span machines.
- **Reference platform.** OpenMM's Reference platform keeps one
  random-number stream for every Context in the process, and it is not
  thread-safe. On Reference, walkers therefore always take turns, even with
  `concurrent=True`. Runs are then reproducible, but with a stochastic
  integrator they are not chunk-invariant or restart-exact, because the
  chunking changes how the walkers' draws interleave. The CPU and CUDA
  platforms keep one stream per Context and have none of these restrictions.

## Throughput

Measured on one GTX 1650 (CUDA, mixed precision): each case in a fresh
process, 50,000 steps per walker after 5,000 warm-up steps, median of 2
repeats. The walkers run OPES with `bias_backend="device"` and `PACE=500`,
with deposition driven from Python; "Single" is one OPES with
`backend="device"`.

| Alanine in water (712 atoms) | Aggregate ns/day | Taking turns (default) | `concurrent=True` |
| --- | ---: | ---: | ---: |
| Unbiased, one Simulation | 1,920 | | |
| Single OPES, `backend="device"` | 1,690 | | |
| 1 walker | | 1,682 | |
| 2 walkers | | 1,663 | 1,579 |
| 4 walkers | | 1,643 | 1,563 |
| 8 walkers | | 1,616 | 1,546 |

| Villin in water (33,305 atoms), one φ/ψ pair | Aggregate ns/day | Taking turns (default) | `concurrent=True` |
| --- | ---: | ---: | ---: |
| Unbiased, one Simulation | 82.3 | | |
| Single OPES, `backend="device"` | 81.7 | | |
| 1 walker | | 81.5 | |
| 2 walkers | | 80.8 | 74.7 |
| 4 walkers | | 80.5 | 74.7 |

Villin used 10,000 steps per walker after 2,000 warm-up steps.

- **Aggregate throughput is fixed on one GPU.** OpenMM Contexts on one GPU do
  not run concurrently, so walkers there divide a fixed aggregate throughput.
  Plain OpenMM shows the same: unbiased alanine in 1, 2 and 4 threads gives
  1,901, 1,815 and 1,787 aggregate ns/day.
- **The walkers' own cost is small.** Eight walkers keep 96% of a single
  walker's aggregate rate, and 84% of unbiased throughput (one biased run:
  88%). On villin, where the system dominates, four walkers keep 98% of
  unbiased throughput.
- **Concurrent threads are slower and use more CPU** (8% on villin). Every
  concurrent thread occupies a CPU core launching kernels: 3.99 cores for 4
  walkers, against 1.37 when they take turns. Hence the default: walkers that
  share a GPU take turns.
- **Several GPUs.** On several GPUs (one walker per `DeviceIndex`), walkers
  integrate concurrently.

## Validation

- **Against PLUMED 2.10.1 `WALKERS_MPI`** (`tests/test_walkers_plumed.py`),
  with `mpirun -np N plumed driver --multi N` on prescribed CV paths, one per
  walker, for 2 and 3 walkers:
  - **OPES_METAD and OPES_METAD_EXPLORE.** Cases: 1D fixed bandwidths; 1D and
    2D periodic paths with per-walker adaptive sigma, Silverman shrinking and
    compression. Walker 0's `KERNELS` and every walker's `COLVAR` (bias, rct,
    zed, neff, nker) agree to 1e-9.
  - **METAD.** Stepped through `MultipleWalkers.step`, with positions set
    along each walker's path. HILLS times, centres and widths agree to
    1e-12, and standard-metadynamics heights exactly. Well-tempered heights
    (relative 2e-5) and the COLVAR bias (5e-5 kJ/mol) differ by the spline
    grid's error at the stretched Gaussian's cutoff kink: PLUMED sums the
    hills exactly.
- **Free energy** ([validation.md](validation.md#multiple-walkers)). On
  alanine dipeptide in water, 5 replicas of 4 walkers × 2.5 ns give
  ΔF = 8.63 ± 0.13 kJ/mol between the φ basins, against 8.56 ± 0.15 for one
  PLUMM OPES bias and 8.61 ± 0.15 for PLUMED `OPES_METAD` (10 replicas × 5 ns
  each), with F(φ) within 0.21–0.25 kJ/mol RMS.
- **Engine tests** (`tests/test_walkers.py`, Reference and CUDA):
  - **One walker.** A one-walker group writes byte-identical outputs to the
    plain bias.
  - **Shared bias.** Three walkers end with bit-identical grids, and each
    deposition holds all three walkers' contributions.
  - **Chunking and checkpoints.** Runs split into chunks, and runs restored
    from checkpoints, reproduce continuous runs bit for bit (stochastic
    walkers on CUDA).
  - **Device batches.** On the device, batches match the host kernel set,
    deltas and `Zed` at every deposition. The batch's incremental `Zed`
    matches the full double sum.
  - **Device against host.** Device walkers match host walkers.
  - **Failures.** A failing walker stops the others and its own error is
    reported.
