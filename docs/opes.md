# OPES_METAD and OPES_METAD_EXPLORE

`plumm.OPES` implements OPES_METAD; `plumm.OPESExplore` implements
OPES_METAD_EXPLORE. Both support one to three variables. By default they require
PLUMM's compiled native backend for direct KDE energy and force evaluation,
with the cutoff-shifted kernel derivative of PLUMED 2.9.x and 2.10.1. This force convention is not the mathematical derivative of the
shifted KDE energy. PLUMED is not needed at runtime.

The native backend evaluates the CVs, kernel sum and atomic forces on the
selected OpenMM platform (Reference or CUDA). Python still manages deposition
unless `backend="device"` or `deposition="device"` is selected. Adaptive sigma
measurement reads CVs each step unless `sigma_tracker="device"` is selected.
See [native backend installation and CV support](native.md).

Explicit `backend="host"` or `bias_backend="customcv"` selects a spline
approximation, with a warning: it differentiates the interpolated energy and
**does not reproduce PLUMED's OPES forces**, especially at low barriers. It is
never selected automatically.

Checkpoints record the force convention, and a checkpoint is restored only
under the convention it was written with. The direct evaluator's cost grows
with the number of compressed kernels.

## OPES_METAD parameters and conventions

| PLUMM | PLUMED OPES_METAD equivalent |
| --- | --- |
| `temperature` | `TEMP`, kelvin |
| `barrier` | `BARRIER`, kJ/mol; default 40 |
| `bias_factor` | `BIASFACTOR`, default `barrier/kT`; must exceed 1, infinity supported |
| `Variable.sigma` | Specified `SIGMA`, in each CV's units |
| `pace` | `PACE`, default 500 integration steps |
| `compression_threshold` | `COMPRESSION_THRESHOLD`, default 1; zero disables merging |
| `adaptive_sigma=False` | `FIXED_SIGMA` |
| `sigma_min` | `SIGMA_MIN`, sequence with one positive lower bound per CV |
| `epsilon`, `kernel_cutoff` | Optional `EPSILON`, `KERNEL_CUTOFF` overrides |

With `a = 1 - 1/gamma`, the bias is

```text
V(s) = a kT log(P(s)/Z + epsilon)
P(s) = sum_k amplitude_k G_k(s) / sum_weights
epsilon = exp(-barrier/(a kT))
cutoff = sqrt(2 barrier/(a kT))
```

`G` is the diagonal Gaussian minus its value at the cutoff, and zero beyond
the cutoff. Deposited amplitudes include the initial/current bandwidth volume
ratio. Weight statistics use the raw `exp(V/kT)` before that rescaling.
Normalisation averages the KDE over the current compressed kernel centers.
Merges preserve amplitude and the first two moments, using minimum-image
differences for periodic CVs and recursive merging when needed.

Shrinking bandwidths follow the sample-size rule
`sigma_i = sigma_i_initial [neff (d+2)/4]^(-1/(d+4))`, subject to `sigma_min`.
This is distinct from automatically estimating initial widths from CV
fluctuations. To enable that estimator, set `sigma_mode="adaptive"`, as
described below.

The initial sum of weights is `epsilon**a`, its squared-weight sum is the
square of that value, and the initial bias is a constant `-barrier` with the
default epsilon. Step zero is reported without deposition. The first kernel
is deposited at `pace`; splitting `bias.step()` calls preserves the schedule.

All CVs must be periodic, or all nonperiodic. Native OPES evaluates kernels
directly even outside nonperiodic grid bounds; periodic differences use the
minimum image. `Variable` bounds and resolution define the diagnostic/FES
grid, not the applied native force resolution. A 3D grid's memory cost grows
as the product of its axis sizes. The explicit CustomCV spline backend still
requires sigma to exceed two grid spacings; this guard does not guarantee
force accuracy.

## Outputs, free energy and reweighting

- `KERNELS` records each deposited kernel **before compression**, with fields
  `time`, CVs, `sigma_<CV>`, `height`, `logweight`. It is not the compressed
  current state and cannot be passed to metadynamics `sum_hills`.
- `COLVAR` records CVs and `opes.bias`, `opes.rct`, `opes.zed`, `opes.neff`,
  `opes.nker`. At deposition/reporting coincidences, the bias is evaluated
  before the update and diagnostics after it, following PLUMED's PRINT order.
- `opes.rct = kT log(sum_weights/counter)` is a weight-statistics diagnostic.
  Do not subtract it as a metadynamics reweighting offset. OPES trajectory
  reweighting uses `logweight = V/kT`; use log-sum-exp numerics when accumulating
  weights. With `extra_biases`, use the total applied bias instead. The
  [trajectory analysis API](reweighting.md) implements these estimators.
- `bias.free_energy()` returns `-kT log(P)` on the grid with no arbitrary
  additive shift; unexplored nodes are `+inf`. `bias.write_fes(path)` and the
  CLI export this KDE estimate with PLUMED-style grid metadata. Periodic
  duplicate endpoints are omitted. Bias derivatives are not exported as FES
  derivatives.
- `bias.free_energy(regularized=True)` returns `-V/a`, a finite bias-inversion
  diagnostic. Regularisation affects sparsely explored regions, so this is
  not identical to the KDE FES.
- Optional `DeltaF` is `F_B-F_A` from integrating the KDE over the supplied
  disjoint CV boxes. It is `nan` until both boxes have nonzero estimated mass.
  It is a sampling diagnostic, not proof of convergence.

Applied and logged bias energies use the same unshifted convention. The grid
interpolates the logarithmic bias, so it approximates the direct KDE between
nodes. Runtime weights use the **actual applied OpenMM bias**. `evaluate(points)`
returns direct KDE energies and CV derivatives for numerical diagnostics.

Checkpoints contain the OpenMM integrator/RNG state, compressed kernels, weight
statistics, normalisation, grid and numerical caches. Restore with the same
configuration/platform and matching output files. The format is PLUMM-specific;
PLUMED STATE files cannot be loaded.

## Validation

The tests compare three prescribed paths with external PLUMED OPES_METAD,
matching thermal constants explicitly. See
[validation results](validation.md).

[Multiple walkers](walkers.md) follow PLUMED's `WALKERS_MPI`. Neighbour
lists are outside this implementation.
The optional [native backend](native.md) moves adaptive-sigma sampling and,
with `bias_backend="device"`, CV/bias/force evaluation, the kernel set
(compression and normalisation) and the kernel density onto the device. With
`deposition="device"`, the force also schedules and performs each deposition
itself ([device-resident deposition](native.md#device-resident-deposition)).

## OPES_METAD_EXPLORE

```python
from plumm import OPESExplore

# Create before the Simulation/Context, using the same Variable definitions.
bias = OPESExplore(system, variables, temperature=300, barrier=40, pace=500,
                   output_dir="outputs/explore")
# Create and initialize simulation, then:
bias.step(simulation, 10000)
bias.save_checkpoint(simulation, "outputs/explore/restart.zip")
```

The CLI supports both fresh runs and restarts:

```bash
plumm run --system alanine --method opes-explore --platform CUDA \
  --steps 10000 --output outputs/explore
plumm run --system alanine --method opes-explore --platform CUDA \
  --steps 10000 --output outputs/explore --resume outputs/explore/restart.zip
```

EXPLORE estimates the sampled target distribution `p_target` directly. Its
defaults and update rules follow PLUMED 2.10:

| Quantity | OPES_METAD | OPES_METAD_EXPLORE |
| --- | --- | --- |
| Bias prefactor `a` | `1 - 1/gamma` | `gamma - 1` |
| Initial kernel width | Input sigma | Input sigma × `sqrt(gamma)` |
| Raw kernel weight | `exp(V/kT)` | 1 |
| KDE denominator | Sum of raw reweighting factors | Number of depositions + 1 |
| Sample size for bandwidth shrinking | Effective sample size | Number of depositions + 1 |
| Default cutoff | `sqrt(2 barrier/(a kT))` | `sqrt(2 barrier/kT)` |

The bias is `V = (gamma-1) kT log(p_target/Z + epsilon)`, where the default
epsilon remains `exp(-barrier/(a kT))`. Input sigma has the same meaning as
PLUMED's EXPLORE `SIGMA`, including when `adaptive_sigma=False` (`FIXED_SIGMA`).
`sigma_min` is an absolute bound applied after scaling and shrinking; it is
not multiplied by `sqrt(gamma)`. Gamma must be finite and greater than one.
These distinctions are described in the
[PLUMED EXPLORE documentation](https://www.plumed.org/doc-v2.10/user-doc/html/_o_p_e_s__m_e_t_a_d__e_x_p_l_o_r_e.html).

Even though raw KDE weights are one, deposited amplitudes still include the
initial/current bandwidth volume ratio. Real reweighting factors are retained
for `neff`, `rct`, and the KERNELS `logweight` field. They do not influence the
EXPLORE KDE, its normalisation or its bandwidth schedule. KERNELS metadata
identifies `OPES_METAD_EXPLORE_kernels`. Step ordering, periodic compression,
grid updates and output formatting follow the same interfaces as OPES_METAD.

For EXPLORE, `free_energy()` and exported FES files contain
`-gamma kT log(p_target)`, with `inf` at unsupported nodes. This is an
**asymptotic target-distribution inversion**, not the equilibrium KDE estimator
used by OPES_METAD. It follows PLUMED's `FES_from_State.py` scaling and becomes
an equilibrium FES estimate only as the sampled distribution approaches the
well-tempered target. `regularized=True` returns `-gamma V/(gamma-1)`.
DeltaF integrates this FES; the same convergence qualification applies.
Trajectory reweighting uses the applied `V/kT`, without subtracting `rct`.

Checkpoints preserve the sample counter through the kernel revision (one
revision per deposition), alongside kernels, diagnostic weights and caches.
Restoring an OPES_METAD checkpoint into OPESExplore is rejected.

## Adaptive sigma, additional biases and update controls

### Fluctuation-based bandwidths

Set `sigma_mode="adaptive"` to match PLUMED `SIGMA=ADAPTIVE` in either OPES
variant. `adaptive_sigma_stride` sets the fluctuation-estimation timescale in
integration steps, defaults to `10*pace`, and must be at least `pace`.
`Variable.sigma` remains a grid-resolution hint in this mode; it is not the
measured kernel width. Specify a suitable `sigma_min` and a sufficiently fine
fixed interpolation grid for the widths you expect.

The implementation measures CVs at every active integration step, skips the
first eligible update, uses periodic minimum-image differences, and follows
PLUMED's online mean/variance recurrence. No kernels are deposited until the
initial measurement window completes. The initial constant bias remains
present during warmup and has zero force. The first deposition applies
PLUMED's gamma correction to the variance and fixes the reference bandwidth
used in amplitude rescaling. Subsequent widths follow the ongoing variance
estimate. `sigma_min` is an absolute floor in each CV's units.

`adaptive_sigma=True` remains the separate sample-size shrinking switch.
Consequently `sigma_mode="adaptive", adaptive_sigma=False` still measures
fluctuations but disables Silverman shrinking, just like PLUMED
`SIGMA=ADAPTIVE FIXED_SIGMA`. Both reference widths and all running statistics
are checkpointed, including when restarting partway through warmup.

```bash
plumm run --system alanine --method opes --platform CUDA \
  --adaptive-sigma --adaptive-sigma-stride 5000 --sigma-min 0.12 0.12 \
  --steps 10000 --output outputs/adaptive
```

By default this exact every-step CV sampling runs through Python/OpenMM context
queries and adds host synchronisation. `sigma_tracker="device"` (CLI
`--sigma-tracker device`) instead samples supported CVs (see [native](native.md)) in a compiled
OpenMM plugin and reads the statistics only at deposition/report steps; see
[native.md](native.md). The bias energy is queried at scheduled
deposition and reporting steps; non-finite energy is checked at those points.
With the default host tracker, the variance estimator is not device-resident. Specified widths retain the
deposition/reporting-interval execution model. Grid resolution is not
automatically changed when widths change. See the
[performance measurements](performance.md) for the cost of CV observations.

### Additional-bias reweighting

`extra_biases=[restraint, force, ...]` implements OPES_METAD `EXTRA_BIAS`.
Accepted entries are OpenMM Force objects or objects exposing `.force`, such
as PLUMM's `HarmonicRestraint`. They must already be in the same System before
constructing OPES. Each must occupy dedicated force groups; ambiguous groups,
duplicate forces, changed groups or exclusion by the integrator are rejected.
The existing forces continue to provide their energies and atomic forces.

At deposition, the raw weight is
`exp((V_OPES + sum(V_extra))/kT)`. The OPES force itself continues to represent
only `V_OPES`. When extras are configured, COLVAR adds `opes.extra_bias`,
`opes.total_bias` and `opes.logweight` (or the corresponding custom label).
These values are measured before deposition, at the same positions as the
logged CVs and OPES bias. KERNELS `logweight` also includes the extras.

This option is rejected for OPESExplore, matching PLUMED's separation of the
two algorithms. The package does not coordinate stepping of independent
adaptive-bias objects passed as extra forces. Add static or externally managed
bias forces and explicitly identify every bias you want to remove in analysis.

### Update windows, exclusions and freezing

- `update_from` and `update_until` are times in ps, accepting OpenMM time
  quantities. Updates occur in `[update_from, update_until)`. The first
  eligible update is skipped, matching PLUMED. Absolute deposition steps
  remain multiples of `pace`.
- `excluded_regions` is a list of half-open boxes, each with one `(low, high)`
  pair per CV. Values use the CV's units. A point in any box suppresses kernel
  deposition while variance measurements continue. Split a periodic region
  crossing the seam into two boxes. Arbitrary PLUMED characteristic-function
  expressions are not parsed by this interface.
- `freeze()` stops both statistical updates and deposition, while preserving
  the applied bias, integration and reporting. `unfreeze()` resumes within the
  configured time window, retaining the accumulated statistics. It does not
  override `update_until`.
- Freeze state is checkpointed. CLI `--freeze` can freeze a resumed run;
  `--unfreeze` resumes one previously frozen. All original constructor
  parameters must still match the checkpoint. Use `--freeze` on restart
  rather than changing `--update-until` in its configuration.

For example, `excluded_regions=[[(-0.3, 0.3), (-pi, pi)]]` suppresses
phi/psi depositions around phi=0. The corresponding CLI option is
`--exclude-region -0.3 0.3 -3.141592653589793 3.141592653589793`.
Repeat the flag for more boxes. `--update-from` and `--update-until` accept ps.
