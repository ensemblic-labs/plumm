# Native CV backend

A small compiled OpenMM plugin, `PlummPlugin::CVBiasForce`, evaluates CVPack
distance, angle, torsion, RMSD, radius-of-gyration, centroid-distance and contact CVs on the platform in double precision. It provides
four opt-in features:

- **Device tracker** — `OPES(..., sigma_mode="adaptive", sigma_tracker="device")`
  samples the adaptive-sigma statistics inside OpenMM's force evaluation and
  keeps PLUMED's running mean/variance on the device. Python reads them only at
  deposition and reporting steps, instead of reading CVs on the host every step.
- **Device bias** — `bias_backend="device"` on `OPES`, `OPESExplore` or
  `Metadynamics` evaluates the CVs, the spline-interpolated grid bias and its
  atomic forces on the device, replacing the `CustomCVForce` path in which OpenMM
  evaluates the bias expression and its CV derivatives on the host every step.
- **Device-resident deposition** — `deposition="device"` (with the device bias)
  makes the force deposit OPES kernels or metadynamics hills by itself, inside
  OpenMM's force evaluation. Python stops the integrator only at reports, not
  at every `pace`. See [device-resident deposition](#device-resident-deposition).
- **Device eABF** — `ExtendedABF(..., backend="device")` runs extended-system
  ABF inside the force: at each step's first evaluation one device thread
  stores the ABF and CZAR samples and moves the extended coordinates, with the
  same scalar code the Reference platform compiles as C++
  (`native/include/PlummExtendedLogic.inc`). See [eABF](abf.md#backends).

CVPack remains the user-facing CV definition; the plugin reads each CV's
parameters and re-implements it. On the grid biases, `backend="device"` selects the
first three features. The defaults are `sigma_tracker="host"` and
`deposition="host"`; `bias_backend` defaults to `"device"` for `OPES` and
`OPESExplore`, which evaluate their compressed kernels directly with PLUMED
2.9.x/2.10.1's force convention (their grids serve the FES, DeltaF and
diagnostics), and to `"customcv"` for `Metadynamics`. An explicit
`bias_backend="customcv"` on OPES selects spline forces, with a warning. All
features require the native build below.

## Build

`pip install` builds the backend through scikit-build-core from
`native/CMakeLists.txt`. It needs CMake ≥ 3.21, a C++17 compiler and the OpenMM
headers of the environment that will run PLUMM, so build without isolation:

```bash
conda activate plumm            # environment.yml includes cmake and scikit-build-core
pip install --no-build-isolation -e .
python -c "from plumm import native; native.load(); print(native.platform_errors())"
```

The CUDA kernels need the CUDA toolkit headers (`cuda.h`). nvcc is not used;
OpenMM compiles the device code at runtime with NVRTC. Without the headers,
CMake warns and builds only the Reference/CPU kernels; pass
`-Ccmake.args=-DCUDAToolkit_ROOT=/usr/local/cuda` if they are installed but not
found. If OpenMM itself is not found, the build warns and installs a pure-Python
package. `-Ccmake.define.PLUMM_NATIVE=OFF` and
`-Ccmake.define.PLUMM_BUILD_CUDA=OFF` select those explicitly.

OpenMM is located from the interpreter running the build
(`openmm.version.openmm_library_path`), then `$CONDA_PREFIX`; override with
`-Ccmake.define.OPENMM_DIR=...`. The libraries are installed into
`plumm/_libs`, with an RPATH to that OpenMM prefix, so rebuild after changing
OpenMM. For an editable install, C++ changes need a reinstall, or
`-Ceditable.rebuild=true` to rebuild on import.

There are no Python bindings to compile. Python creates a `CVBiasForce` by
generating its XML and calling `openmm.XmlSerializer.deserialize` (loading the
library registers the serialization proxy). Context-dependent calls (tracker
state, CV values, grid updates) use a small `extern "C"` API through ctypes on
the C++ objects behind OpenMM's Python `Force` and `Context`, so no SWIG
version has to match the one that generated OpenMM's bindings.

For C++ development without pip, a direct CMake build installs into the
git-ignored `src/plumm/_native`, which is searched first:

```bash
cmake -S native -B build/native && cmake --build build/native -j && cmake --install build/native
```

`plumm.native.describe(force)` returns a CV bias force's CVs, tracking settings
and grid, parsed from its XML.

### With NVIDIA cuPotential

[`Dockerfile.cupotential`](../Dockerfile.cupotential) builds PLUMM with
[NVIDIA cuPotential](https://github.com/NVIDIA/cuPotential)'s OpenMM plugin (`nv_openmm_plugin`), so that
cuPotential's `NonbondedForce`, `LangevinMiddleIntegrator` and `MonteCarloBarostat` can run under PLUMM's biases.
The plugin's released packages pin an OpenMM older than PLUMM needs, so the image builds the plugin's source
(Apache 2.0) against OpenMM 8.6.1 and takes only cuPotential's prebuilt runtime library from the release. That
runtime is NVIDIA proprietary software under its own licence: keep images built from this file in private
registries. The image needs a host driver that supports CUDA 13.4.

```bash
docker build -f Dockerfile.cupotential -t plumm:cupotential .
docker run --rm -it --gpus all plumm:cupotential
```

The build applies the patches in [`docker/cupotential/`](../docker/cupotential/README.md) to the plugin's source.
`device-energy.patch` makes cuPotential's `NonbondedForce` add its energy to OpenMM's energy buffer on the device,
as OpenMM's own forces do, instead of returning it as a host value; `CUPO_PLUGIN_DEVICE_ENERGY=0` selects the host
readback.

With `OPESExpanded`, a plugin barostat stays in the System it drives, outside the expanded bias's energy evaluation.
Under a barostat, cuPotential's `NonbondedForce` needs an explicit box safety factor (for example
`nv.NonbondedForce(force, nv.NonbondedForce.DefaultNPTBoxSafety)`), since the expanded bias evaluates it in a
Context without one; `OPESExpanded` refuses the automatic factor. `tests/test_cupotential.py` covers both and runs
when the plugin loads (`PLUMM_TEST_CUPOTENTIAL=1` requires it).

## Use

```python
# Everything on the device: tracker (adaptive widths), bias and forces, deposition.
bias = OPES(system, variables, sigma_mode="adaptive", adaptive_sigma_stride=5000,
            sigma_min=[0.1, 0.1], backend="device", report_interval=50000)
# The same, feature by feature (backend cannot be combined with these):
bias = OPES(system, variables, sigma_mode="adaptive", adaptive_sigma_stride=5000,
            sigma_min=[0.1, 0.1], sigma_tracker="device", bias_backend="device",
            deposition="device", report_interval=50000)
# Each feature also works alone, e.g. Metadynamics(..., bias_backend="device").
```

```bash
plumm run --system alanine --method opes --platform CUDA --adaptive-sigma \
  --backend device --sigma-min 0.12 0.12 --output outputs/device-bias
```

`backend="device"` refuses `extra_biases`, which device-resident deposition
cannot see; use `bias_backend="device"` (and `sigma_tracker="device"`) with
host deposition there.

Supported CVs:

- single-term `cvpack.Distance`, `cvpack.Angle` and `cvpack.Torsion`, with or
  without `pbc`;
- `cvpack.RMSD` (OpenMM `RMSDForce`: optimal superposition, no periodic
  boundary conditions);
- `plumm.RMSD`, PLUMED's `RMSD` with separate alignment and displacement
  weights (see [PLUMED's RMSD](rmsd.md));
- `cvpack.RadiusOfGyration` and `RadiusOfGyrationSq` (`RGForce`);
- `cvpack.CentroidFunction("distance(g1,g2)", ...)` between two groups,
  mass-weighted or not;
- `cvpack.NumberOfContacts`, and in general any CVPack CV that is a
  `CustomNonbondedForce` with one interaction group, a cutoff, no parameters
  and an energy expression in `r` (see [protein CVs](#protein-cvs)).

`OPESExpanded(backend="device")` uses a second compiled force,
`ExpandedEnergyForce` (see [stacked biases and multithermal OPES](expanded.md)).

Other CVs raise before a force is added to the System. The plugin supports CUDA (single device),
Reference and CPU. OpenCL and HIP are not built.

## How it works

### Protein CVs

These CVs reproduce OpenMM's own forces, which CVPack wraps, in double
precision:

- **Angle.** `CustomAngleForce`'s θ: acos of the normalised dot product, or
  asin of the cross product within 0.99 of ±1. One thread per CV, like
  distances and torsions.
- **Radius of gyration.** `RGForce`: the RMS distance from the geometric
  center, without periodic boundary conditions (or its square). One work group
  per CV.
- **Centroid distance.** `CustomCentroidBondForce`'s `distance(g1,g2)`: weighted
  centroids (masses unless CVPack passes weights), with the minimum image if
  periodic. One work group per CV. Each centroid group is registered with
  OpenMM as a particle group, so atom reordering keeps it within one periodic
  image.
- **Pair sums** (`NumberOfContacts`). `CustomNonbondedForce` with one
  interaction group: the sum of E(r) over distinct unordered pairs of group 1 ×
  group 2, without self pairs or exclusions, below the cutoff, times OpenMM's
  switching polynomial beyond the switching distance, with the minimum image
  if periodic.
  - **Code generation.** The plugin reads the force's own groups, exclusions,
    cutoff, switching distance and energy expression (e.g.
    `(1/(1+x^6))/N0; x=r/r0`), so custom step functions work. OpenMM's
    `ExpressionUtilities` turns E(r) and dE/dr (Lepton) into device code, one
    kernel per CV.
  - **Pairs.** A grid-stride loop covers all |g1|·|g2| pairs. A pair appearing
    in both orders (atoms in both groups) counts once. Excluded pairs that
    would be counted are evaluated in the same loop and subtracted.
  - **Determinism.** Block partial sums are combined in a fixed order, and
    unit forces accumulate as 64-bit fixed point, as OpenMM's force buffers
    do, so results are deterministic.
  - **Reordering.** Contact atoms are marked as non-interchangeable for atom
    reordering, but not grouped. Grouping would merge, for example, a protein
    with all its solvent into one reordering molecule.
- **Reference/CPU.** The same definitions run on the host, with Lepton
  `ExpressionProgram`s for pair sums. A plugin must not instantiate Lepton's
  `CompiledExpression`: its layout depends on `LEPTON_USE_JIT`, which is
  defined when OpenMM is built but not in its installed headers.

Validation (`tests/test_native_bias.py`), on Reference and CUDA (single, mixed
and double precision):

- **Cases:**
  - an alanine angle;
  - Rg of the heavy atoms with Rg² of all atoms;
  - mass-weighted and unweighted centroid distances;
  - heavy-atom contacts over overlapping groups with the molecule's bonded
    exclusions;
  - two contact CVs in a random periodic box: overlapping groups, exclusions
    including one across the boundary, the default switched step function,
    and `1/(1+x^8)` with a hard cutoff.
- **Agreement with the `CustomCVForce` path:** device energies match within
  1e-9 kJ/mol, CVs within 1e-12 and forces within 2e-6 relative, and forces
  also match finite differences. In double precision the CUDA CV values equal
  OpenMM's exactly in spot checks.
- **Serialization:** a round trip of these CV types preserves them exactly.
- **OPES:** a short run on contacts plus Rg with `backend="device"` matches the
  `CustomCVForce` backend (grids, positions, KERNELS and COLVAR within 1e-8).

**Throughput.** The benchmark is villin in TIP3P (33,305 atoms) with a 2D OPES
bias on heavy-atom contacts (289 atoms, about 42k pairs, r0 = 0.45 nm,
normalised to the initial count) and their radius of gyration. It ran at pace
500 on a GTX 1650 at full clock, in fresh processes with 3 × 2,000-step
windows (`--cvs contacts`, [performance](performance.md)):

| Case | ns/day | vs unbiased |
| --- | ---: | ---: |
| Unbiased | 80.27 | 1.000 |
| `CustomCVForce` (default) | 70.72 | 0.881 |
| Device bias, host deposition | 76.39 | 0.952 |
| `backend="device"` | 76.14 | 0.949 |

The device path removes most of the `CustomCVForce` overhead (12% → 5%). The
remaining 5% is real work: FP64 evaluation of about 42k pairs every step on a
GPU with slow double precision.

### Tracking

For tracking alone, the plugin installs a `CVBiasForce` without a grid. That
force contributes no energy or force and shares the OPES bias force group. With
the device bias, the bias force itself tracks. Its `ForceImpl` decides on the host
(no device synchronisation) whether an evaluation is a sample:

- the tracker is active (set by `OPES.step()` unless frozen, cleared on return);
- the Context step count is greater than the last processed step, so energy
  queries, repeated evaluations and minimisation at the same step are ignored;
- the Context time lies in `[update_from, update_until)` ps;
- the first eligible step only starts updates, as in PLUMED.

The first force evaluation of step *k* uses step *k*'s coordinates, the same
coordinates the host path reads after step *k*−1 completes. A sample launches
one kernel with one thread per CV. It reads `posq` (plus `posqCorrection` in
mixed precision), evaluates the CV in double precision using OpenMM's distance,
minimum-image and torsion conventions, wraps periodic values like
`Variable.normalize`, and applies the same recurrence as `OPES._sample_sigma`,
with `tau = min(count, adaptive_sigma_stride)`. The step bookkeeping and
counter stay on the host; only mean, M2 and the last values live on the device.
A pending current step is processed before statistics are downloaded.

RMSD CVs use a second kernel with one 128-thread work group per CV. As in
OpenMM's `RMSDForce`, the reference is centred over the group on the host, and
the RMSD follows Coutsias et al. (doi:10.1002/jcc.20110):
`sqrt((Σ|x−x̄|² + Σ|ref|² − 2λ)/N)`, where λ is the largest eigenvalue of the
4×4 quaternion matrix built from the correlation matrix. OpenMM computes the
centroid and correlation matrix on the device but downloads them and solves
the eigenproblem on the host for every evaluation. The tracker instead keeps
the whole calculation on the device: deterministic shared-memory reductions in
double precision, then one thread solves the eigenproblem and applies the
statistics update. The eigenpair comes from Newton's method on the
characteristic polynomial, started below its smallest root (as Theobald's QCP),
and the largest row of the adjugate; a degenerate eigenvalue falls back to
cyclic Jacobi rotations, which alone would take most of the kernel's time in
double precision on a GPU with slow FP64. The Reference/CPU
kernel uses the same algorithm in C++ (`PlummCVBiasKernels.h`,
`PlummPlumedRMSDLogic.inc`).

PLUMED's COORDINATION and CONTACTMAP (`plumm.Coordination`,
`plumm.ContactMap`) are CV type 8, a switching sum: pairs of points (particles
or weighted centres) with PLUMED's RATIONAL switching functions, shared by the
host and device as `PlummSwitchingLogic.inc`. Their particles take pair-sum
slots, so values and unit forces follow the pair sums' path (block partial
sums, 64-bit fixed-point forces). Centres are computed first, one work group
each, and their forces passed to their members afterwards; when every pair
shares its first point (a centre's coordination with a group) that point's
force is reduced per work group. See [switching-function CVs](switching.md).

CVs in a fitted frame (`plumm.FrameDistance`, `plumm.FrameCoordination`,
PLUMED's FIT_TO_TEMPLATE) are CV type 9: template atoms and points take group
slots, coordination partners pair-sum slots. One work group per CV aligns the
template with the PLUMED RMSD code's rotation and eigen-solver and passes the
forces through the alignment (`plummPlumedRotationGradient`). See
[CVs in a fitted frame](frame.md).

OPES integrates directly between deposition/report events when the tracker is
active, rather than one step at a time. At each event boundary it downloads the
statistics. At the first deposition it uploads the gamma-scaled variance, and on
checkpoint restore it uploads the saved statistics. Checkpoints have the same
format as with the host tracker, but the System hash differs, so the two cannot
be mixed on restart.

On CUDA the tracker registers `ComputeForceInfo` particle groups for each CV.
This prevents atom reordering from swapping or separately wrapping molecules
that contain tracked atoms, so raw `posq` differences remain valid for
non-periodic distances and RMSD groups spanning molecules. A reorder listener
also refreshes the atom mapping. Without the group registration, a
non-periodic intermolecular distance or RMSD would be off by up to a box
length after reordering; with it, the tests agree within 3e-14.

### Device bias

With a grid, every evaluation of the bias force group runs four kernels and
never returns data to the host:

1. CV values and the forces on their atoms for dE/ds = 1, using OpenMM's bond
   and torsion force formulas (one thread per distance/torsion);
2. RMSD, as above, plus `RMSDForce`'s gradient: the rotation matrix from the
   top quaternion eigenvector and per-particle forces
   `(R·ref − (x − x̄))/(N·rmsd)` (one work group per RMSD);
3. V(s) and ∂V/∂s from the spline grid in one thread, adding the energy to
   OpenMM's energy buffer;
4. accumulation of `∂V/∂s · (−∂s/∂x)` into OpenMM's 64-bit fixed-point force
   buffer, with forces formed in double precision.

The interpolation is OpenMM's own `SplineFitter`, as used by the reference
tabulated functions behind `CustomCVForce`, built and evaluated on the device:

- **Construction (at each grid update).** The host uploads only the node values.
  The device then writes the derivative fields that `create2DSpline`/
  `create3DSpline` compute: the second derivatives in 1D; d1, d2 and d12 in 2D;
  d1, d2, d3, d12, d13, d23 and d123 in 3D. The passes run in SplineFitter's
  order, and each is linear in the values along a grid line, with one matrix
  shared by every line on that axis. See [spline construction](#spline-construction).
- **Evaluation (each step).** The bias kernel builds only the coefficients of the
  cell it needs, from that cell's corner values and derivatives. It uses
  OpenMM's 16×16 bicubic and packed 64×64 tricubic weights, copied verbatim into
  `PlummSplineTables.h`, in the same summation order. Then it evaluates them
  with ports of `evaluate*Spline`/`evaluate*SplineDerivatives`, including the
  interval search.

OpenMM instead computes 16 or 64 coefficients for every cell on the host after
each update. For a 48³ grid that is about 49 ms per update and a 54 MB upload,
against 4.5 ms and a 0.9 MB upload here (GTX 1650, including the upload).
Periodic arguments are
wrapped as OpenMM wraps them, and a nonperiodic CV outside its grid gives zero
energy and force. The host still checks OpenMM's periodic-spline requirement
(equal first and last points on every line) and raises `OpenMMException`, since
the device cannot. Grids needing more than 512 MB for values and fields
are rejected.

When tracking is enabled on the same force, the statistics update reuses the CV
values computed in that evaluation. `getCollectiveVariableValues()` is provided
for PLUMM's scheduled observations; it evaluates the CVs on the device at the
current coordinates and downloads them.

### Overlap with the rest of the force evaluation

The CV and bias kernels are small. Most are one work group and latency-bound,
so in order with the rest of a force evaluation they leave the device idle
around them. A Context's CV forces therefore enqueue their kernels on a queue of
their own, on CUDA a stream of the highest priority, and run beside the
nonbonded work:

- a pre-computation forks that queue from the Context's once the buffers are
  cleared, before any force is enqueued;
- the CV forces share it, in order, so the frame-alignment cache still sees the
  forces before;
- a post-computation joins it back before the forces are used.

Forces reach OpenMM's buffer by atomic fixed-point adds (the expanded bias's
scaled forces too), so the result is the same to the bit. An evaluation that
asks for the energy stays in order, since OpenMM's kernels add to the energy
buffer's first element non-atomically. `PLUMM_OVERLAP=0` turns the queue off.

Throughput on an RTX 5080 (Ryzen 7 9700X; bonds to H constrained, 2 fs, mixed
precision; one simulation per GPU; ns/day with `PLUMM_OVERLAP=0` and with the default). Replica 0 is OneOPES's
OPES_METAD_EXPLORE with walls; replica 7 adds three OPES_METAD_EXPLORE and the multithermal OPES_EXPANDED.

| System | replica 0, `PLUMM_OVERLAP=0` | replica 0 | replica 7, `PLUMM_OVERLAP=0` | replica 7 |
|---|---:|---:|---:|---:|
| Trypsin | 457 | 549 | 345 | 388 |
| Abl SH3 | 574 | 704 | 427 | 478 |
| Chignolin | 1338 | 1453 | 890 | 1007 |

The overlap matters more the faster the nonbonded work, beside which PLUMM's kernels are a larger share of the step.

## Validation

### Device bias

`tests/test_native_bias.py` and the device-bias benchmark cases cover:

- energies, forces and CV values versus `CustomCVForce` at six perturbed
  coordinate sets, on random nonconstant grids, for 1D distance, 2D periodic
  torsions, 1D RMSD, 3D periodic torsions and 3D nonperiodic distances. In a
  separate check on Reference and CPU, the 1D distance, 2D torsion and 3D
  distance cases agreed exactly (zero difference) and RMSD within
  4e-11 kJ/mol/nm at |F| ≈ 300 (Jacobi versus JAMA eigenvectors). CUDA double
  precision agreed within the 2⁻³² fixed-point force resolution
  (≲5e-7 kJ/mol/nm);
- CUDA mixed and single precision versus a double-precision Reference
  evaluation at the device coordinates: CV values within 1e-12, forces within
  2e-6 of the largest force. In mixed precision the `CustomCVForce` backend
  differed from the device bias by about 2e-5 of the largest force, consistent
  with its single-precision CV evaluation;
- central finite differences of the device energy;
- zero energy and force outside a nonperiodic grid;
- OPES (fixed and adaptive widths, host and device tracker), OPES EXPLORE and
  well-tempered metadynamics runs with split `step()` calls: grids, positions,
  `COLVAR` and `KERNELS`/`HILLS` agree with the `CustomCVForce` backend within
  1e-8 on Reference and CUDA double;
- four successive grid updates per case (2D and 3D periodic torsions, 3D
  distances, RMSD), each matching `CustomCVForce` after the device rebuilds its
  spline fields; rejection of a periodic grid with unequal endpoints;
- checkpoint/restore with both trackers, serialization of the grid, validation
  before any force is added, and the CLI option.

### Tracker

`tests/test_native_tracker.py` and the `adaptive-device` benchmark test cover:

- per-step value/statistics agreement with a host replay, and no extra samples
  from energy/force queries or while inactive;
- the update window and skipped first update;
- host versus device OPES and OPES EXPLORE on the oscillator (distance, with an
  extra bias), alanine (two periodic torsions) and alanine heavy-atom RMSD to a
  perturbed reference, with split `step()` calls,
  freeze/unfreeze and update windows. Grids, kernels, statistics, positions,
  `KERNELS` and `COLVAR` agree within 1e-8, with identical sample and
  deposition counts. Reference oscillator runs were bitwise identical;
- checkpoint/restore during warmup and while frozen, matching an uninterrupted
  run within 1e-12;
- a 300-particle periodic fluid with rectangular and triclinic boxes,
  unwrapped input coordinates, PBC and non-PBC CVs (including an RMSD group)
  spanning different molecules, and 1,200 CUDA steps through atom reordering. Device values agree
  with an independent double-precision Reference evaluation at the device
  coordinates within 1e-10 in both CUDA double and mixed precision;
- serialization (including RMSD references), C++ errors raised as
  `openmm.OpenMMException`, validation errors and the CLI option;
- the protein benchmark harness (`adaptive-device`) for both torsion and RMSD
  workloads, matching the host-tracker case on a synthetic fixture.

A separate check at 20 points along an alanine trajectory compared the device
heavy-atom RMSD with OpenMM's `RMSDForce` on the Reference platform at the same
coordinates: maximum differences were 3e-16 to 1e-15 on Reference, CPU and CUDA
in double, mixed and single precision.

Run them with `PLUMM_TEST_NATIVE=1` to fail, rather than skip, when the build is
missing, and `PLUMM_TEST_CUDA=1` for the CUDA variants.

In CUDA mixed precision the device statistics differ from the host path at the
1e-7 level, because `CustomCVForce` evaluates CVs in single precision there
while the tracker uses double precision from `posq + posqCorrection`.

## Throughput

Villin in TIP3P (33,305 atoms), CUDA mixed precision, GTX 1650 Ti at a 30 W
limit, grid bias on φ/ψ torsions (129 × 129) or on the RMSD of the 289 heavy
atoms (401 points), pace 500, three 2,000-step windows per case in fresh
processes. Values are ns/day, relative to the unbiased case in brackets:

| Case | Torsions | RMSD |
| --- | ---: | ---: |
| unbiased | 78.61 | 79.06 |
| fixed widths, `CustomCVForce` | 72.68 (0.925) | 74.28 (0.940) |
| fixed widths, device bias | 78.77 (1.002) | 78.03 (0.987) |
| adaptive, host tracker | 60.59 (0.763) | 65.65 (0.830) |
| adaptive, `CustomCVForce` + device tracker | 73.08 (0.930) | 73.49 (0.930) |
| adaptive, device bias + device tracker | 78.77 (1.002) | 78.20 (0.989) |

With the device bias and tracker, a grid bias on this system runs at unbiased
throughput (torsions) or within 1.5% of it (RMSD), and adaptive widths cost
nothing over fixed ones. A 500-step Nsight trace of the torsion cases:

| Torsions, 500 steps | Kernel launches | Synchronous DtoH calls | Async DtoH calls | DtoD MB |
| --- | ---: | ---: | ---: | ---: |
| unbiased | 15,125 | 6 | 500 | 2.082 |
| fixed widths, `CustomCVForce` | 20,125 | 1,006 | 500 | 2.082 |
| fixed widths, device bias | 16,625 | 6 | 500 | 2.082 |
| adaptive, device bias + tracker | 17,124 | 6 | 500 | 2.082 |

With the device bias, host transfers during integration are those of the
unbiased run; the bias adds three kernels per step (CVs, bias, forces) and one
more on sampled steps. The `CustomCVForce` path adds 1,000 synchronous
downloads and 5,000 launches per 500 steps (`copyState`, the inner-context force
evaluation and the host-side bias expression).

### Device kernel density (OPES)

With `bias_backend="device"`, OPES and OPES EXPLORE also keep the kernel set
and build the kernel density on the device. At each deposition Python computes
the new kernel's width, amplitude and weight sums, then calls
`CVBiasForce.depositKernel` (see [device kernel set](#device-kernel-set-opes)),
which returns Zed and the kernel and delta counts. Python then makes the same
incremental-versus-full decision as `_rebuild_grid`, with the device's max(P)
in its error bound. `CVBiasForce.updateBiasFromKernelSet` accumulates either
the removed and added kernels of that deposition (incremental, clamped at zero)
or the whole set (full rebuild). Like `updateBiasFromKernels`, which takes
kernels from the host, it:

1. gathers `sum_k a_k*(exp(-q/2)-exp(-cutoff²/2))` at every grid node, in kernel
   order. It uses the same per-dimension `(Δ/σ)²` accumulation, cutoff and
   `numpy.round` periodic differences as `OPES._accumulate_grid`, at
   `numpy.linspace` node coordinates;
2. forms `prefactor*kT*log(P/(normalisation*Zed)+ε)`, copying the last periodic
   node from the first;
3. rebuilds the spline fields in place, and returns max(P).

Each kernel also carries a conservative integer index box: the nodes within
`sqrt(cutoff²)·σ` plus a two-node margin, modulo the period for periodic axes.
Nodes outside a kernel's box skip it with integer comparisons only; nodes inside
apply the full test, so the pruning is exact. This matters on GPUs with slow
double precision.

The host `grid` and `_probability_sum` are refreshed from the device only when
read (FES, DeltaF, checkpoints, `bias.grid`). Restoring a checkpoint uploads
the saved probability grid and rebuilds the bias from it on the device, as
during the run. Agreement with the host path is
tested directly on random kernels (1D, 2D periodic, 3D; reset and incremental;
P within 1e-12) and through full runs, including a low-barrier run in which the
incremental branch is taken. There, both backends make identical decisions and
agree within 1e-8.

### Compensated incremental updates (high barriers)

The bias is `prefactor·kT·log(P/(N·Zed)+ε)`, so errors in P matter relative to
ε·N·Zed. OPES therefore applies an incremental update (only the removed and
added kernels) while an accumulated error bound stays below
`1e-5·ε·N·Zed`, and otherwise rebuilds P from all kernels. The bound also
forces a rebuild at least every 128 updates. With plain double accumulation the
bound would grow by `8·eps·(max P + Σ|a|)` per update; at high barriers
(`BARRIER=50` kJ/mol, ε ≈ 7e-10) that exceeds the tolerance at once, and every
deposition would be a full rebuild of all kernels on every grid node.

P is therefore kept as an unevaluated double-double `high+low` on every backend:
NumPy (`OPES._accumulate_compensated`), Reference/CPU and CUDA.
- **Incremental updates** add each kernel term exactly with TwoSum, accumulate
  the rounding parts in `low`, and renormalise. A removed kernel's term is
  recomputed from the same row with the same arithmetic, so it cancels exactly.
  The only rounding is in `low`, of order eps² relative to the running sums, so
  the bound grows by `4·(m+2)·eps²·(max P + Σ|a|)` for m changed kernels
  (`plumm.opes._incremental_error`, and the same expression on the device).
- **Full rebuilds** remain a plain sum with `low` zeroed.
- **Outputs:** after renormalisation `high` is P rounded to double, so the
  bias, FES, max(P) and outputs use `high`.
- **Checkpoints** store `low` too; a checkpoint without it loads with `low` = 0.

At high barriers the bound holds, and full rebuilds happen only at the
128-update refresh. All backends take the same decisions. Max(P), which every
update needs, is also folded into the accumulation pass as a per-group
reduction, instead of a separate single-work-group pass over the grid.

Tests (`tests/test_compensated_density.py`):
- adding and then removing a large, wide kernel restores P and `low` bit for
  bit (plain double accumulation does not);
- at `BARRIER=50`, incremental updates are taken (over 50 in a row) and P stays
  within 1e-12 of a fresh full rebuild;
- the CUDA, Reference and NumPy backends make identical decisions;
- checkpoints without `low` still restore.

Per deposition (solvated alanine, 257² grid, pace 10, GTX 1650, Nsight
Systems), the KDE accumulation averages 0.04 ms and max(P) 0.008 ms; a full
rebuild of about 1,300 kernels costs 1.4 ms, every 128 depositions. The three
spline passes, about 1.1 ms at 257², are the main per-deposition cost: every
deposition changes N·Zed, and with it the whole bias.

### Device kernel set (OPES)

The OPES kernels themselves also live in the `CVBiasForce`, as rows
`[center, sigma, amplitude]`. `depositKernel` mirrors
`plumm._opes_kernels.KernelEstimator.deposit` (PLUMED's `addKernel` and
`updateNorm`), in its order of operations:

1. **Compression** (one work group). A parallel argmin, which keeps the first
   index on ties as `numpy.argmin` does, finds the nearest kernel within
   `compression_threshold²`, with `numpy.round` periodic differences. Thread 0
   merges into it, preserving the first two moments and floor-wrapping periodic
   centers. The loop repeats for the merged kernel (recursive merging), and
   each absorbed kernel is removed in tiles, preserving order (Python
   `list.pop`). Thread 0 records the removed (negative) and added (positive)
   kernels as deltas, exactly as `_delta_kernels`.
2. **Normalisation.** Every work group sums pair terms into a partial sum.
   These are either the full double sum over kernel pairs or parts A and B of
   the incremental update (each delta against each kernel). The device takes
   the same full-or-incremental choice as `_updateZn` (empty set, no deltas, or
   `N² < 3ND + 2D² + 100`). One thread adds the partials in a fixed order,
   subtracts the delta–delta terms (part C) and forms Zed.
3. It downloads `[Zed, N, deltas, Σ|delta amplitude|]`, which is one small
   transfer per deposition. If Zed is not finite and positive, Python asks for
   the full sum (`computeKernelNormalization`), as the host estimator does.

`plumm._opes_kernels.DeviceKernelEstimator` keeps the weight sums, revision
counter and Zed on the host. It downloads kernels and deltas only when they are
read (checkpoints, `evaluate`, `estimator.kernels`), so the per-deposition
cost does not depend on the number of kernels. Checkpoints have the host
estimator's format. Restoring uploads the kernel set (`setKernelSet`) before the next
deposition. `include/PlummKernelSet.h` contains the same algorithm on the host,
which the Reference and CPU platforms run.

Tests compare the device kernel set with `KernelEstimator` at every one of 150
random depositions:

- **Cases:** 1D, 2D periodic, 3D and 3D periodic grids, with compression
  (recursive merges included) and without it (the set outgrows the initial
  device capacity).
- **Tolerances:** kernel counts, delta counts, kernels and deltas within
  1e-12, Zed within 1e-10, and full-sum Zed within 1e-12.
- **Other tests:** round trip and validation, an estimator restore that
  continues in a new Context, and full OPES runs against the host backend.
  The runs check kernels, Zed, grids, positions and outputs within 1e-8.
- **Platforms:** Reference and CUDA. On CUDA, a 600-deposition sequence made
  identical merge decisions to within 5e-14 relative.

Per-deposition host time, alanine in vacuum, CUDA mixed precision, pace 10,
129² grid, GTX 1650 at full clock:

| Kernels (no compression) | Host estimator | Device kernel set |
| ---: | ---: | ---: |
| 500 | 0.16 ms | 0.065 ms |
| 1,000 | 0.32 ms | 0.064 ms |
| 2,000 | 0.64 ms | 0.065 ms |

With compression (threshold 1, 108–141 kernels) the host estimator took
0.20–0.24 ms and the device 0.08 ms. With compression the gain is small
in absolute terms. Without compression, and in very long runs or with frequent
deposition, host cost grows linearly with the kernel count while the device
call does not.

### Spline construction

`plummSplineLine` (in `PlummCVBiasKernels.h`) ports `SplineFitter::createSpline`
with its arithmetic: a natural (Thomas) or periodic (Sherman–Morrison)
tridiagonal solve, followed by `evaluateSplineDerivative` at each node. It
matches SplineFitter bit for bit. Its output is linear in the line values, so
at Context creation `plummSplineOperator` applies it to unit vectors to obtain
each axis's matrix M. The inverse of the spline system decays geometrically
away from the diagonal (about 0.27 per node on a uniform grid), so entries
below 1e-19 of a row's largest are dropped. That leaves at most 70 per row, at
every grid size. Each pass then computes `out = M·in` along every line, with
one thread per grid node in compressed sparse rows. On random line values of
magnitude 50 it agrees with SplineFitter within 4e-12, which is 5e-16 relative
to the largest derivative.

Times per call on a GTX 1650 (alanine, 200 kernels; KDE + bias + splines, and
host upload + splines):

| Grid | Delta KDE update | Full KDE rebuild | Upload + splines |
| --- | ---: | ---: | ---: |
| 65² | 0.13 ms | 0.51 ms | 0.12 ms |
| 129² | 0.31 ms | 1.2 ms | 0.30 ms |
| 257² | 1.30 ms | 3.9 ms | 1.2 ms |
| 32³ | | | 0.93 ms |
| 48³ | | | 4.5 ms |
| 64³ | | | 14 ms |

3D grids, with seven passes of up to 70 FP64 multiply-adds per node, are bound
by arithmetic and memory traffic on a GPU with slow double precision.

### Device metadynamics hills

With `bias_backend="device"`, `Metadynamics` adds each hill on the device
(`CVBiasForce.addHillToBiasGrid`): one thread per node adds PLUMED's stretched
Gaussian, `height·s·(exp(−q)−exp(−6.25))` for `q = Σ(Δ/σ)²/2 < 6.25`, to the
bias node values, and then rebuilds the splines. The differences follow
`Variable.difference`'s periodic convention, at `numpy.linspace` node
coordinates. Each last periodic node is computed at its first node's
coordinates, so the equal endpoints that the periodic splines require stay
bitwise equal without a copy. The host `grid` downloads only when read (FES,
DeltaF, checkpoints), and checkpoints have the host backend's format.

Tests compare 25 random hills (centers up to 5% outside the domain) with the
host `_deposit` on 1D, 2D periodic, 3D and 3D periodic grids: node values
within 1e-12 of the largest, exactly equal periodic endpoints, and energies
equal to the host table's. Full runs match the CustomCVForce backend (grids,
positions, COLVAR and HILLS within 1e-8), and a checkpoint resumes
identically, on Reference and CUDA.

Per hill on the GTX 1650 (alanine, CUDA mixed precision):

| Grid | CustomCVForce (host hill + table upload) | Device bias, host hill + upload | Device hill |
| --- | ---: | ---: | ---: |
| 129² | 3.7 ms | 0.86 ms | 0.30 ms |
| 257² | 17 ms | 3.2 ms | 1.2 ms |
| 32³ | 13 ms | 2.6 ms | 1.3 ms |
| 48³ | 45 ms | 6.7 ms | 5.2 ms |

The remaining time is spline construction, which dominates in 3D.

### Device-resident deposition

With `deposition="device"`, scheduling and deposition move into the force:

- **Scheduling (host C++, no GPU synchronisation).** `CVBiasForceImpl` sees
  the first evaluation of every step for tracking. It also decides,
  from the step count and time alone, when a deposition is due: every `pace`
  steps, inside the update window, after updates have started (PLUMED skips
  the first eligible step, as the tracker does), and while active (not frozen).
- **Deposition (device).** In that evaluation, before its energy and forces,
  the device computes the bias V at the current CVs, then runs one thread of
  the scalar logic. For OPES this is the weight, the bandwidth with
  adaptive-sigma initialisation and Silverman shrinking, the amplitude and the
  weight sums. For metadynamics it is the well-tempered height. It also checks
  for skips and errors: warmup, excluded regions, the CV domain, weights,
  bandwidths and Zed. Then it commits the kernel set, Zed, the grid decision,
  the density and splines (OPES) or the hill and splines (metadynamics),
  through the kernels described above. Every launch reads its parameters, and a
  skip flag, from device memory, so launch sizes never depend on device
  results.
- **One shared source.** That scalar logic is
  `native/include/PlummDepositionLogic.inc`, written without preprocessor
  directives. The Reference/CPU kernels compile it as C++, and the CUDA source
  receives it as a stringified macro argument, so both platforms run the same
  code. It mirrors `OPES._process_update`/`_deposit`/`_rebuild_device_grid`
  and `Metadynamics.step`/`_deposit` step by step.
- **Records.** Each deposition writes a record (CVs, widths, height, log-weight,
  status) to a 256-entry device buffer; the host keeps its time and step.
  Python reads the records and the estimator state at reports and at the end of
  each `step()` call. From these it writes `KERNELS`/`HILLS` rows, updates the
  Python-side state (checkpoints have the same format), and raises any device error
  with the step at which it occurred. When the buffer fills, the force moves
  the records to the host, and the kernel-set capacity follows an upper bound
  refreshed from the device every 256 depositions. Without reports, the host
  therefore synchronises once per 256 depositions.

Evaluation order matches host-driven deposition. The deposition uses the
coordinates at the start of the step and the bias before it; the forces of that
step already use the new bias. Reports read the bias energy before the step's
deposition (`CVBiasForce::getBiasEnergy`, which does not process the step), as
PLUMED's PRINT does.

OpenMM 8.6's `Context::getState(Energy)` asks every force for forces too, so
there is no energy-only evaluation to defer a deposition to. The deposition
therefore happens in full in the first evaluation of the step, and every later
evaluation of that step sees one bias. A Monte Carlo barostat's two energy
evaluations at a deposition step therefore both use the new bias, as they do
when Python deposits between steps.

Requirements: `bias_backend="device"`; with `sigma_mode="adaptive"`,
`sigma_tracker="device"`; and no `extra_biases`, because the device does not
see other forces' energies. Device errors are raised at the next report or at
the end of `step()`, rather than at the failing step.

**Validation** (`tests/test_device_deposition.py`, Reference and CUDA):

- **Agreement with host-driven deposition.** Compared with the same device
  backend under host-driven deposition, runs agree on depositions, kernels,
  Zed, weight sums, widths, grids, positions and KERNELS/HILLS/COLVAR files
  (within 1e-8). The cases are OPES, OPES EXPLORE, adaptive OPES with the
  device tracker, metadynamics and alanine with chunked `step()` calls.
  - On Reference they are bitwise identical.
  - On CUDA only grid and kernel values differ, by at most 7e-15 (device
    versus NumPy `exp`/`log`).
- **Long runs.** 700 depositions between host stops exercise record spills,
  kernel-set growth past 300 kernels and incremental grid updates.
- **Other behaviour:**
  - update windows, excluded regions, and freeze and unfreeze;
  - checkpoints, with identical outputs after resuming;
  - errors raised with the failing step;
  - the evaluation semantics above;
  - validation, and the CLI.

**Measurements** (GTX 1650 at full clock, CUDA mixed precision, adaptive-sigma
OPES with the device tracker, 20,000 steps after warmup, reports off). Nsight
Systems over a 2,000-step light vacuum run at pace 10 counted 1,754
device-to-host copies with host-driven deposition and 26 with device-resident
deposition, which were setup and the ends of `step()` calls. Throughput:

| System, settings | Pace | Host-driven | Device-resident |
| --- | ---: | ---: | ---: |
| Vacuum alanine, 129², barrier 8 | 50 | 2,516 ns/day | 2,722 ns/day (+8%) |
| Vacuum alanine, 129², barrier 8 | 10 | 1,550 ns/day | 1,841 ns/day (+19%) |
| Solvated alanine, 129², barrier 8 | 50 | 1,557 ns/day | 1,608 ns/day (+3%) |
| Solvated alanine, 129², barrier 8 | 10 | 1,098 ns/day | 1,229 ns/day (+12%) |

About 0.2 ms of host round trip is saved per deposition. The 712-atom
solvated system is the alanine validation system.


## Limits

- Only the CVs listed above; other CVPack CVs (e.g. `ResidueCoordination`,
  path and helix-content CVs, `ShortestDistance`) need the `CustomCVForce`
  backend. A grid of one to three CVs, all periodic or all nonperiodic, as
  OpenMM's tabulated functions require.
- With `deposition="host"` (the default), Python drives each deposition at
  `pace` intervals: one CV and energy read, then a few device calls.
  `deposition="device"` removes that, but not with `extra_biases`, and it
  raises device errors only at the next report or at the end of `step()`.
- Spline construction (about 1.1 ms per deposition at 257² on a GTX 1650) is
  the main cost of frequent deposition, since every deposition changes N·Zed
  and hence the whole bias.
- One work group per RMSD CV; very large RMSD groups (many thousands of atoms)
  would benefit from a multi-group reduction.
- With the device tracker, a CV leaving a non-periodic grid domain is detected at
  the next deposit/report observation, not every step (as with specified widths).
- Sampling uses the first evaluation of the bias force group in each step. For
  OpenMM's standard integrators, and for Monte Carlo barostats (which evaluate
  the current energy before a trial move), that is at the step's starting
  coordinates. A custom integrator or Context-state update whose first
  evaluation is elsewhere would change which coordinates are sampled.
- Single CUDA device; no OpenCL/HIP kernels.
