# Solvated-protein performance benchmarks

`python -m plumm.benchmarking` measures the throughput of OPES and OPES
EXPLORE grid biases on a solvated protein, with the `CustomCVForce` backend or
the [native backend](native.md).

## Reproduce a comparison

```bash
# Run in the environment containing PLUMM, OpenMM and CVPack.
# Preparation is separate from timing and requires no network download.
python -m plumm.benchmarking prepare \
  --output outputs/protein-benchmark/prepared --box-edge 7

# Six cases, two CV workloads, serial fresh processes, shuffled case order.
python -m plumm.benchmarking suite \
  --prepared outputs/protein-benchmark/prepared \
  --output outputs/protein-benchmark/throughput --steps 2000 --repeats 3 --cooldown 30

# Separate, instrumented runs for attribution. These are not headline speeds.
python -m plumm.benchmarking suite \
  --prepared outputs/protein-benchmark/prepared \
  --output outputs/protein-benchmark/profile \
  --cases fixed adaptive --steps 2000 --repeats 1 --cooldown 30 --profile
```

Output locations must be new. Raw systems, states, timings and profiler files
belong under ignored `outputs/` or `validation/` directories. A suite writes a
JSON record for each successful case, an incremental `summary.json` and a
Markdown throughput table. Instrumented cases also write a Markdown table
of call counts, inclusive/exclusive milliseconds, and exclusive percentages
beside their JSON record. Errors fail the suite; unavailable CUDA platforms
are not silently replaced with CPU. `--platform CPU --cpu-threads N` is available
for explicit comparisons. `--method opes-explore` selects EXPLORE.

For CUDA, `nvidia-smi` snapshots outside each timed window record clocks,
temperature, power limits, thermal flags, and cumulative thermal-event counters.
Counter increases detect thermal throttling even if it clears before the final
snapshot. A flagged window is saved as `valid_for_comparison: false`, then the
run fails rather than entering the suite's throughput ranking. This does not
change clock, power, or fan settings. `--cooldown` adds up to 60 idle seconds
between cases. Missing CUDA telemetry invalidates the run because it cannot
prove that hardware clocks were stable. Even unflagged runs need inspection
for clock variation and competition from other workloads.

### System and numerical settings

The default input is OpenMM's bundled `app/data/test.pdb`, labelled **Villin
N68H in explicit water**. Preparation strips the original solvent and ions,
retains the protonated protein, and adds a cubic TIP3P solvent box with 0.15 M
salt and charge neutralization. The 7 nm box contains approximately 33,000
atoms. `--box-edge 10` produces a larger workload near 100,000 atoms. An
alternative complete, protonated protein can be supplied with `--pdb`.

The force field is Amber14 with TIP3P, PME with a 1 nm cutoff and `5e-4`
Ewald error tolerance, constrained hydrogen bonds and rigid water. Dynamics
use LangevinMiddle at 300 K, 1/ps friction, and a 2 fs timestep, without a
barostat. CUDA uses mixed precision and deterministic force accumulation.
Preparation minimizes for up to 1,000 iterations and relaxes for 10,000 NVT
steps. This short relaxation is a performance fixture, not an equilibrated
production ensemble or a free-energy convergence study.

The cache stores the serialized System, full-precision positions and velocities
in a State, and a PDB for topology. Timed cases use the State coordinates, not
the rounded PDB coordinates. SHA-256 hashes verify the cache on loading. Input
structure and force-field hashes, software versions, GPU/driver, seeds, actual
platform properties, and bias/CV settings are recorded with the results.

Each case starts from this same prepared state in a fresh process and warms up
for 1,000 steps. Three consecutive 2,000-step windows are timed in the commands
above, with an energy read to synchronize at each boundary. Setup, JIT
compilation, warmup, and result serialization are outside the timed windows.
Windows continue the same trajectory; they are not independent replicas or
confidence intervals. Raw window times and kernel counts are retained so drift
and bias-state growth are visible. Run on an otherwise idle GPU.

### Cases

| Case | Timed operation | Purpose |
| --- | --- | --- |
| `unbiased` | Bulk `Simulation.step` without a bias force | OpenMM baseline |
| `unbiased-single-step` | `Simulation.step(1)` in a Python loop | Cost of returning to Python every step |
| `frozen` | Populated OPES grid, frozen, bulk `Simulation.step` | Applied native CV/bias force cost |
| `frozen-single-step` | Same frozen setup, Python loop over individual steps | Native bias plus per-step host orchestration |
| `fixed` | `OPES.step`, specified constant widths | Deposition, compression, normalization and table updates |
| `adaptive` | `OPES.step`, fluctuation-estimated widths | Adds per-step CV reads and variance updates; energy reads stay at deposition/reporting intervals |
| `adaptive-device` | As `adaptive`, with `sigma_tracker="device"` | Compiled tracker samples statistics inside OpenMM |
| `frozen-device-bias`, `fixed-device-bias`, `adaptive-device-bias` | As `frozen`, `fixed`, `adaptive-device`, with `bias_backend="device"` | CVs, bias and forces in the compiled plugin |
| `fixed-device-deposit`, `adaptive-device-deposit` | As the device-bias cases, with `backend="device"` | Deposition inside the force; Python stops only at the end of a window |

The default suite runs the first six cases; `--cases` selects others. Three
more cases isolate CV observation overhead on a frozen bias:

| Case | Timed operation | Purpose |
| --- | --- | --- |
| `frozen-cv-read` | Individual steps, each followed by `getCollectiveVariableValues` | Extra CV observation cost with the same frozen-bias preparation protocol |
| `frozen-derivatives-single-step` | Individual steps with zero-valued probe parameters registered | Cost of making CVs available as energy derivatives |
| `frozen-derivative-read` | Same probe setup, reading derivatives after each step | Alternative CV readout without an inner kinetic-energy calculation |

These three use specified widths during warmup and freeze the resulting
nonconstant bias. The derivative cases add `p_i*s_i` to the force expression
with `p_i=0`, then request the corresponding energy derivatives; this readout
exists only in the benchmark.

The frozen cases retain a nonconstant bias generated during warmup. They bypass
the OPES scheduler during timing and perform no CV observations or reporting.
Fixed and frozen cases share the same warmup protocol. Adaptive and fixed
trajectories can diverge, so differences between their wall times are workload
comparisons, not exact causal decompositions of identical trajectories.

Both sigma modes disable sample-size/Silverman shrinking by default to isolate
fluctuation-based adaptation; `--shrink` enables it in both. Defaults are pace
500, adaptive-sigma stride 500, barrier 20 kJ/mol, and bias factor 8. Warmup must
cover the adaptive stride, and warmup/window lengths must be multiples of pace.
There is no COLVAR/KERNELS file I/O, trajectory output, extra bias, or basin
analysis in any timed case. OPES's reporting schedule still runs at pace.

Three workloads are provided:

- `torsions`: phi/psi of an interior protein residue, using two CVPack torsions
  and a 129 × 129 periodic grid. Specified widths are 0.25 rad, floors 0.1 rad.
- `rmsd`: CVPack RMSD of protein heavy atoms to the prepared structure, using
  a 401-point grid on [0, 1.5] nm. Specified width is 0.03 nm, floor 0.01 nm.
  This benchmark requires a single protein chain; ordinary covalently connected
  protein coordinates remain whole under OpenMM's molecule handling.
- `contacts`: heavy-atom contacts (289 atoms, about 42k pairs, r0 = 0.45 nm,
  normalised to the initial count) and their radius of gyration, a 2D grid
  (see [protein CVs](native.md#protein-cvs)).

Bandwidth floors keep these short, folded-protein runs resolved on the spline
grids. Initial adaptive widths can be floor-limited. Record the actual widths
and kernel counts when comparing cases. These are small-kernel-count workloads;
long-run compression/normalization scalability needs a separate experiment.

## Host timing attribution

`--profile` wraps methods on the particular simulation/bias instances, restoring
them afterwards. Nested timings record both inclusive and exclusive wall time:

- `integration`: `Simulation.step`, including native force evaluation and any
  waits inside OpenMM.
- `cv_read`: `CustomCVForce.getCollectiveVariableValues`, including evaluation,
  transfer and synchronization performed by that call.
- `cv_derivative_read`: the parameter-derivative read, including
  evaluation, transfer and synchronization, without requesting kinetic energy.
- `bias_energy_read`: the separate bias-force-group energy request.
- `time_read`: scheduler time queries.
- `sigma_statistics`: Python variance updates.
- `deposition`, `estimator_update`, `kernel_compression`, `normalization`:
  nested OPES update stages.
- `grid_construction`, `table_parameters`, `table_upload`: NumPy grid work,
  table parameter conversion, and `updateParametersInContext` respectively.
- `observation`, `reporting`: enclosing observation and reporting work.
- `boundary_sync`: the final full-system energy read in each timed window.
- `measurement`: the outer window; its exclusive time includes the scheduler,
  Python loop, and timer bookkeeping outside wrapped calls.

**Do not add inclusive times of nested categories.** Exclusive times partition
the measured window. Host calls may overlap asynchronous GPU execution, and
later reads can wait for earlier work. These wall timings cannot by themselves
separate kernel execution from device synchronization. Profiling inserts no
extra synchronization inside the window, but wrappers have measurable cost.
Use uninstrumented runs for throughput.

## CUDA tracing with Nsight Systems

With `nsys` and the optional system `libnvToolsExt` library installed:

```bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=nvtx --nvtx-capture=plumm.measurement \
  --capture-range-end=stop -e NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
  --output=outputs/protein-benchmark/adaptive-trace \
  python -m plumm.benchmarking run \
    --prepared outputs/protein-benchmark/prepared \
    --output outputs/protein-benchmark/adaptive-trace.json \
    --case adaptive --cv torsions --steps 1000 --repeats 1 --profile --nvtx

nsys stats --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,nvtx_sum \
  outputs/protein-benchmark/adaptive-trace.nsys-rep
```

Only the first timed window is captured with these options; preparation and
warmup are excluded by the `plumm.measurement` NVTX range. Repeat with
`--case fixed` and distinct output paths to compare synchronization, copies,
launch counts, and CV/bias kernels. The nested NVTX ranges identify the Python
call sites. CUDA API and GPU activity durations can overlap: do not add their
totals to estimate elapsed time. Nsight runs have additional instrumentation
overhead and are not throughput measurements.
The environment setting is required because this benchmark emits NVTX ranges
with string messages; Nsight otherwise searches only registered strings and
generates no trace report.

## Results

The 7 nm prepared box contains **33,305 atoms**, including 582 protein atoms:
CUDA mixed precision on a GeForce GTX 1650 at a 30 W power limit, OpenMM 8.6.1,
CVPack 0.13.0. Figures are medians of three consecutive 2,000-step windows
after 1,000 warmup steps, each case in a fresh process, every window clear of
the thermal guard. Values are ns/day, with throughput relative to the unbiased
case of the same suite in brackets.

| Case | Torsions | RMSD |
| --- | ---: | ---: |
| unbiased | 78.61 | 79.06 |
| fixed widths, `CustomCVForce` | 72.68 (0.925) | 74.28 (0.940) |
| fixed widths, device bias | 78.77 (1.002) | 78.03 (0.987) |
| adaptive, host tracker | 60.59 (0.763) | 65.65 (0.830) |
| adaptive, `CustomCVForce` + device tracker | 73.08 (0.930) | 73.49 (0.930) |
| adaptive, device bias + device tracker | 78.77 (1.002) | 78.20 (0.989) |

With the host tracker, OPES samples the CV every active adaptive step but
queries the bias energy only on scheduled deposition or reporting steps, so its
cost is the per-step CV read of `CustomCVForce`: 2,000 reads per 2,000-step
window against four for fixed widths. A non-finite bias energy is detected at
the next scheduled deposit or report. The [native backend](native.md#throughput)
removes the read and the host evaluation of the bias; its Nsight traces show
the same host transfers during integration as an unbiased run.

Contacts and radius of gyration, pace 500, relative to unbiased (80.27
ns/day): `CustomCVForce` 0.881, device bias 0.952, `backend="device"` 0.949.

Device-resident deposition (pace-500 windows of 5,000 steps, pace-50 windows
of 2,000 steps), relative to unbiased:

| Pace, CV | Unbiased | Device bias, host deposition (fixed / adaptive) | `backend="device"` (fixed / adaptive) |
| --- | ---: | ---: | ---: |
| 500, torsions | 78.47 ns/day | 1.017 / 1.017 | 1.016 / 1.019 |
| 500, RMSD | 79.59 ns/day | 0.981 / 0.991 | 0.992 / 0.989 |
| 50, torsions | 80.96 ns/day | 0.959 / 0.983 | 0.993 / 0.981 |

At this size a 2 fs step takes about 2 ms, so OPES with the device bias costs
nothing measurable with either deposition path; differences, including biased
cases slightly above unbiased, are within the run-to-run spread of about ±2%.
Device-resident deposition pays off for small systems and frequent deposition
([native backend](native.md#device-resident-deposition)).

These are execution-cost measurements on one system with short windows and few
compressed kernels; they do not quantify long-run compression cost, much larger
proteins, multiple walkers or free-energy convergence.

```bash
python -m plumm.benchmarking suite --prepared outputs/protein-benchmark/prepared \
  --output outputs/protein-benchmark/device-bias \
  --cases unbiased frozen frozen-device-bias fixed fixed-device-bias adaptive adaptive-device adaptive-device-bias \
  --cvs torsions rmsd --steps 2000 --repeats 3 --warmup 1000 --cooldown 30
python -m plumm.benchmarking suite --prepared outputs/protein-benchmark/prepared \
  --output outputs/protein-benchmark/device-deposition \
  --cases unbiased fixed-device-bias fixed-device-deposit adaptive-device-bias adaptive-device-deposit \
  --cvs torsions rmsd --steps 5000 --repeats 3 --warmup 1000 --cooldown 30
```
