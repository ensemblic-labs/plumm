# ACEMD 5 backend

`plumm.acemd` runs PLUMM collective variables, biases and enhanced-sampling schemes on the GPU inside the ACEMD 5
engine (`acemd-engine`), without invoking OpenMM during dynamics. OpenMM is used only to build the `openmm.System`
topology and parameters; CV evaluation, bias forces, adaptive-sigma tracking, spline grid evaluation and extended-system
dynamics run in CUDA kernels compiled into `libplumm_acemd.so` (`native/acemd/`).

All Python arguments, CV values, energies and PLUMED-format output tables (`COLVAR`, `KERNELS`, `HILLS`, DRR gradient
files, `EXCHANGES`, `REPLICA_INDEX`) use OpenMM/PLUMED units (nm, radians, kJ/mol, ps). Conversions to and from ACEMD's
internal units (Å, kcal/mol, AKMA) are performed inside the CUDA kernels.

## Build

ACEMD 5 support is optional and does not affect standard OpenMM installs (`pip install --no-build-isolation -e .` does
not build `native/acemd/`).

Build `acemd-engine` (`libacemd5.so`) providing bias-hook C API v2 (`acemd5_bias_api_version() == 2`, available from
[ensemblic-labs/acemd-engine](https://github.com/ensemblic-labs/acemd-engine)) and put its `python/` directory on
`PYTHONPATH`. Then compile `native/acemd/` against the CUDA toolkit and install `libplumm_acemd.so` into
`src/plumm/_acemd/`:

```bash
cmake -S native/acemd -B native/acemd/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build native/acemd/build -j
cmake --install native/acemd/build
```

Set `CMAKE_CUDA_ARCHITECTURES` to match the target GPU (for example `75` for Turing, `80`/`86` for Ampere, `89` for Ada
Lovelace, `90` for Hopper). `PLUMM_ACEMD_LIBRARY` overrides the library search path.

Check availability and run the ACEMD test suite (set `PLUMM_TEST_ACEMD=1` to fail rather than skip when ACEMD is
unavailable, `PLUMM_TEST_PLUMED=1` to also run the direct `plumed driver` oracle test, and optionally
`PLUMM_ACEMD_DHFR_DIR` to run the periodic PME CUDA-graph test on DHFR instead of the built-in solvated alanine
dipeptide box):

```bash
python -c "from plumm import acemd; print(acemd.available(), acemd.library_path())"
PYTHONPATH=/path/to/acemd-engine/python PLUMM_TEST_ACEMD=1 pytest -v tests/test_acemd.py
PYTHONPATH=/path/to/acemd-engine/python PLUMM_TEST_ACEMD=1 PLUMM_TEST_PLUMED=1 pytest -v tests/test_acemd.py
```

## Supported CVs and methods

Collective variables are defined with the same `plumm.Variable` and CVPack/PLUMM objects used by the OpenMM backend and
evaluated on the device in FP64:

- `cvpack.Distance`, `cvpack.Angle`, `cvpack.Torsion` (with or without `pbc`);
- `cvpack.RadiusOfGyration` and `RadiusOfGyrationSq`;
- `cvpack.CentroidFunction("distance(g1,g2)", ...)` (mass-weighted or unweighted, with or without `pbc`);
- `cvpack.RMSD` (optimal superposition);
- `plumm.RMSD` (PLUMED optimal or simple alignment, squared or unsquared, separate alignment and displacement weights,
  with or without `pbc`, sharing `native/include/PlummPlumedRMSDLogic.inc`);
- `plumm.Coordination` and `plumm.ContactMap` with `plumm.Center` and `plumm.RationalSwitch` (sharing
  `native/include/PlummSwitchingLogic.inc`);
- `plumm.FrameDistance` and `plumm.FrameCoordination` in a `plumm.FittedFrame` (`FIT_TO_TEMPLATE TYPE=OPTIMAL`), with
  template deduplication within each CV set, an FP64 dual-number bytecode evaluator for arbitrary Lepton expressions in
  `(x, y, z)`, and sparse active-atom force scatter for solvent coordination.

Switching-sum CVs with up to 256 participating atoms and 64 centers run in a single fused CUDA kernel with shared-memory
coordinate caching and force accumulation; larger switching CVs use a multi-block kernel path. Group CVs (`plumm.RMSD`,
`cvpack.RMSD`, radius of gyration, centroid distance) use warp-shuffle reductions and scans.

Biases and sampling schemes in `plumm.acemd`:

- **`AcemdOPES`** and **`AcemdOPESExplore`**: direct GPU kernel evaluation (256-thread warp-shuffle reduction) with
  `PlummKernelSet` compression (`native/include/PlummKernelSet.h`), specified or GPU-resident Welford adaptive-sigma
  tracking (`sigma_mode="adaptive"`), `update_from`/`update_until`, `excluded_regions`, and `extra_biases` reweighting.
- **`AcemdMetadynamics`**: standard (`bias_factor=None`) and well-tempered (`bias_factor > 1`) metadynamics with PLUMED
  stretched-Gaussian hills (`cutoff = 6.25`). By default (`grid=True`), hills are deposited onto a 1D–3D GPU cubic
  spline grid matching OpenMM's `SplineFitter` (`native/acemd/PlummAcemdSpline.cuh`), giving $O(1)$ per-step evaluation
  regardless of hill count. `grid=False` selects direct hill summation.
- **`AcemdExtendedABF`**: GPU-resident extended-system ABF and CZAR (`native/include/PlummExtendedLogic.inc`), running
  the extended Langevin dynamics and ABF/CZAR bin accumulators inside ACEMD's CUDA graphs. Provides `gradients()`,
  `counts()`, `free_energy()`, and `write_gradients()` in PLUMED DRR format.
- **`AcemdHarmonicRestraint`**, **`AcemdUpperWall`**, **`AcemdLowerWall`**, **`acemd_combine_walls`**, and
  **`AcemdMovingRestraint`**: GPU restraints and walls (zero host callbacks during MD when static; exact PLUMED
  trapezoidal work for `AcemdMovingRestraint`).
- **`AcemdOPESExpanded`**: GPU-resident `OPES_EXPANDED` with `plumm.MultiThermal` (`ECV_MULTITHERMAL`), reading ACEMD's
  device physical potential energy buffer and fusing the `(1 + dV/dU)` physical force multiplier into ACEMD's force
  summation while leaving other PLUMM CV biases unscaled. Updates `DeltaF` and `rct` in place without invalidating CUDA
  graphs and writes PLUMED-format `COLVAR` and `DELTAFS` tables.
- **`AcemdBiasStack`** and **`run_acemd`**: combine multiple hooks on one ACEMD run, automatically ordering any
  `extra_biases` before the OPES hook that reads their device energy pointers and auto-enabling the Monte Carlo barostat
  when present on the OpenMM `System`.
- **`read_plumed_acemd`**: translates PLUMED input files (`FIT_TO_TEMPLATE`, funnel `MATHEVAL` walls, `COORDINATION`,
  `CONTACTMAP` + `COMBINE`, `RMSD`, `GYRATION`, `ECV_MULTITHERMAL`, `OPES_EXPANDED`, `OPES_METAD_EXPLORE`) directly into
  ACEMD GPU bias hooks.
- **`AcemdSimulation`**: persistent initialized ACEMD engine handle supporting chunked `step(n)`, coordinate/velocity/box
  updates (`set_state`), `potential_energy_kJ()`, and `recompute_forces()`.
- **`AcemdMultipleWalkers`**: multiple ACEMD simulations sharing one `AcemdOPES`, `AcemdOPESExplore`, or
  `AcemdMetadynamics` bias (PLUMED `WALKERS_MPI` semantics). Walkers on distinct GPUs integrate concurrently; walkers
  sharing a GPU take turns in rank order. Walker 0 writes `KERNELS`/`HILLS`; every walker writes its own `COLVAR`.
- **`AcemdReplicaExchange`** and **`AcemdMPIReplicaExchange`**: Hamiltonian replica exchange across `AcemdSimulation`
  instances (in-process or one replica per MPI rank via pairwise `sendrecv`, supporting CUDA MPS on a single GPU or
  multi-GPU execution) with optional per-replica PLUMM biases or `AcemdBiasStack`, `bias_order="consistent"` and
  `bias_order="plumed"`, counter-based RNG, `EXCHANGES` / `REPLICA_INDEX` logs, and default per-replica
  `{rank}/trajectory.xtc` output (controlled by `trajectory_interval`, defaulting to `exchange_interval`; any positive
  integer is accepted, with multiples of `exchange_interval` aligning every frame with `REPLICA_INDEX`; `0` or `False`
  disables it; skipped automatically for replicas that already configure native ACEMD trajectory output).

## Usage

### OPES with a wall (`extra_biases`)

```python
import cvpack, math
from plumm import RMSD, Variable
from plumm.acemd import AcemdOPES, AcemdUpperWall, run_acemd

rmsd_var = Variable(RMSD(positions, ca_atoms, type="optimal", pbc=True, name="ca_rmsd"), 0.05, 0.0, 2.0, 100)
com_var = Variable(
    cvpack.CentroidFunction("distance(g1,g2)", unit.nanometer, [g1, g2], pbc=True, weighByMass=True, name="com_d"),
    0.05, 0.05, 5.0, 100,
)

with (
    AcemdUpperWall(com_var, at=3.0, kappa=200.0, system=system) as wall,
    AcemdOPES([rmsd_var], system=system, temperature=300, barrier=30, pace=500,
              report_interval=500, extra_biases=[wall], output_dir="opes_out") as bias,
):
    result = run_acemd(system, positions, biases=[wall, bias], steps=250_000, timestep=4.0,
                       temperature=300.0, damping=1.0, thermostat=True, precision="mixed")
```

### Well-tempered metadynamics on a GPU spline grid

```python
from plumm.acemd import AcemdMetadynamics

with AcemdMetadynamics([phi, psi], temperature=300, height=1.2, bias_factor=6.0,
                       pace=500, report_interval=500, grid=True, output_dir="metad_out") as metad:
    metad.run(system, positions, steps=6_250_000, timestep=4.0, temperature=300.0)
    fes = metad.free_energy()  # asymptotic -gamma/(gamma-1) * V(s) on the Variable grid
```

### Extended-system ABF (eABF + CZAR)

```python
from plumm.acemd import AcemdExtendedABF

with AcemdExtendedABF([phi, psi], temperature=300, bins=36, full_samples=500,
                      seed=42, report_interval=500, output_dir="eabf_out") as eabf:
    eabf.run(system, positions, steps=6_250_000, timestep=4.0, temperature=300.0)
    centers, fes = eabf.free_energy("czar")
    eabf.write_gradients()
```

### Multiple walkers and Hamiltonian replica exchange

```python
from plumm.acemd import AcemdMultipleWalkers, AcemdOPES, AcemdReplicaExchange, AcemdSimulation

# Multiple walkers sharing one OPES bias
w0 = AcemdOPES([phi, psi], temperature=300, barrier=40, pace=500, report_interval=500, output_dir="w0")
w1 = AcemdOPES([phi, psi], temperature=300, barrier=40, pace=500, report_interval=500, output_dir="w1")
with AcemdMultipleWalkers([w0, w1]) as mw:
    mw.run([sys0, sys1], [pos0, pos1], steps=500_000, timestep=4.0, temperature=300.0, seeds=[1, 2])

# Hamiltonian replica exchange
sims = [
    AcemdSimulation(sys0, pos0, biases=[b0], timestep=4.0, temperature=300.0, seed=101),
    AcemdSimulation(sys1, pos1, biases=[b1], timestep=4.0, temperature=300.0, seed=102),
]
with AcemdReplicaExchange(sims, [b0, b1], temperature=300.0, exchange_interval=500,
                          seed=42, output_dir="hrex_out", bias_order="consistent") as hrex:
    hrex.step(500_000)
    print(hrex.acceptance_rates())
```

## Architecture and CUDA graphs

Each PLUMM hook registers a `compute_fn` and optional `step_fn` with ACEMD through `acemd5_add_bias_hook`:

- **`compute_fn`** runs inside ACEMD's `launch_restraints` on `bondStream_`, overlapping PME and direct-space nonbonded
  work inside captured CUDA graphs. Forces accumulate into ACEMD's planar `forceExt_` buffer (kcal/mol/Å) and energies
  into a dedicated slot of ACEMD's `energy_` buffer (kcal/mol).
- **`step_fn`** runs on the host outside CUDA graphs at step 0, every `step_period` steps (`gcd(pace, report_interval)`
  for OPES and Metadynamics, `report_interval` for eABF, 1 for `AcemdMovingRestraint`, 0 for static restraints/walls),
  and at the final step. When a deposition updates the bias, returning `ACEMD5_BIAS_STEP_RECOMPUTE_FORCES` triggers an
  immediate force refresh before the next integration kick; returning `ACEMD5_BIAS_STEP_DROP_GRAPHS` invalidates captured
  CUDA graphs only when a direct kernel/hill device buffer grows. GPU spline-grid Metadynamics (`grid=True`) updates the
  grid in place without reallocation and never invalidates CUDA graphs.

## Performance and validation

Measured on a single NVIDIA GeForce RTX 4090 (24 GiB, CUDA 12.8 / 13.1, OpenMM 8.6.1, CVPack 0.13.0), mixed precision,
AMBER force fields, PME (9 Å cutoff, 7.5 Å LJ switch), constrained H-bonds, rigid SETTLE water, HMR (`4.032 amu` on
proteins, `4.0 amu` on solvated alanine dipeptide), 4 fs timestep, LangevinMiddle thermostat at 300 K (`pace = 500`,
`report_interval = 500`), compared against OpenMM-PLUMM with `backend="device"`:

### Solvated protein throughput (mixed precision, 4 fs)

| System (atoms) | Workload | ACEMD-PLUMM (ns/day) | OpenMM-PLUMM (ns/day) | Speedup |
| --- | --- | ---: | ---: | ---: |
| DHFR (23,558) | Unbiased | 8,178 | 1,730 | 4.73× |
| | OPES 2D torsion | 6,785 | 1,691 | 4.01× |
| | WT-MetaD 2D torsion (`grid=True`) | 6,421 | 1,712 | 3.75× |
| | eABF 2D torsion (36×36 bins) | 6,271 | 1,619 | 3.87× |
| | OPES Cα-RMSD (50 atoms) + COM wall | 5,111 | 1,663 | 3.07× |
| | OPES Coordination + Center | 6,596 | 1,669 | 3.95× |
| TYK2 (48,940) | Unbiased | 5,112 | 1,126 | 4.54× |
| | OPES 2D torsion | 4,402 | 1,098 | 4.01× |
| | WT-MetaD 2D torsion (`grid=True`) | 4,192 | 1,109 | 3.78× |
| | eABF 2D torsion (36×36 bins) | 4,107 | 1,108 | 3.71× |
| | OPES Cα-RMSD (50 atoms) + COM wall | 3,600 | 1,090 | 3.30× |
| | OPES Coordination + Center | 4,239 | 1,093 | 3.88× |
| BACE (69,983) | Unbiased | 3,697 | 891 | 4.15× |
| | OPES 2D torsion | 3,143 | 866 | 3.63× |
| | WT-MetaD 2D torsion (`grid=True`) | 3,019 | 866 | 3.49× |
| | eABF 2D torsion (36×36 bins) | 2,954 | 861 | 3.43× |
| | OPES Cα-RMSD (50 atoms) + COM wall | 2,757 | 859 | 3.21× |
| | OPES Coordination + Center | 3,085 | 863 | 3.58× |

With `grid=True`, DHFR metadynamics throughput stays flat across hill counts: 6,441 ns/day at 0 hills, 6,483 ns/day at
2,000 hills, and 6,465 ns/day at 10,000 hills (53.5 µs/step). Direct OPES evaluation on DHFR runs at 7,216 ns/day at 100
kernels, 6,369 ns/day at 500 kernels, 4,242 ns/day at 2,000 kernels, and 2,628 ns/day at 5,000 kernels.

### Abl SH3–p41 `OneOPES_MultiCV` (33,732 atoms, NPT, 1× RTX 4090)

Measured on the 33,732-atom Abl SH3–p41 system (amber03, TIP3P, 1.0 nm cutoff, PME, Monte Carlo barostat at 1 bar / 300 K,
8 replicas with `FIT_TO_TEMPLATE` funnel walls, 10,900-water `NV9` coordination, `rg`, 53-pair `cmap`, Cα-RMSD wall,
4 `AcemdOPESExplore` biases, and `AcemdOPESExpanded` `ECV_MULTITHERMAL` up to 370 K; HREX every 2 ps) at 250-ns compressed
kernel load (606 + 106 + 22 + 66 kernels, 25 multithermal temperatures):

| Configuration | Timestep | Per-replica (ns/day) | Aggregate (ns/day) |
| --- | --- | ---: | ---: |
| Single replica, unbiased (NPT) | 2 fs | 2,272 | 2,272 |
| Single replica, replica 0 (`walls` + 2D OPES) | 2 fs | 1,087 | 1,087 |
| Single replica, replica 7 (all CVs + `OPES_EXPANDED`) | 2 fs | 730 | 730 |
| 8-replica `AcemdReplicaExchange` (in-process, sequential) | 2 fs | 98.5 | 788 |
| 8-replica `AcemdMPIReplicaExchange` + CUDA MPS (0 kernels) | 2 fs | 255.3 | 2,042 |
| 8-replica `AcemdMPIReplicaExchange` + CUDA MPS (250-ns load) | 2 fs | 252.8 | 2,022 |
| 8-replica `AcemdMPIReplicaExchange` + CUDA MPS (250-ns load, HMR 4 amu) | 4 fs | 479.6 | 3,837 |

### Parity, NVE conservation and free-energy convergence

- **Periodic step-0 parity (DHFR, 23,558 atoms, mixed precision, `deterministic=True`):** across all eight supported CV
  types (`Distance`, `Angle`, 2D `Torsion`, `RadiusOfGyration`, mass-weighted `CentroidFunction`, `cvpack.RMSD`,
  `plumm.RMSD` equal and unequal weights, `Coordination` with `Center`, and `ContactMap` `cmdist`), CV values match
  OpenMM Reference to $\le 7.6\times 10^{-14}$, energies to $\le 2.1\times 10^{-13}$ kJ/mol, and atomic forces to
  $\le 7.8\times 10^{-5}$ kJ/mol/nm (FP32 force-buffer truncation).
- **NVE conservation (DHFR, 2 fs, 100 ps, mixed precision):** linear total-energy drift is `-0.00043` kcal/mol/atom/ns
  unbiased, `-0.00033` with `AcemdHarmonicRestraint`, `+0.00028` with `AcemdUpperWall` on Cα-RMSD, and `-0.00045` with a
  frozen 50-kernel 2D `AcemdOPES` bias (detrended RMS fluctuation `5–6e-5` kcal/mol/atom across all cases).
- **25 ns solvated alanine dipeptide (2,050 atoms, 2.8 nm TIP3P box, Amber14, HMR 4 amu, 4 fs, 300 K):**
  $\Delta F = F(C_{7\text{ax}}) - F(C_{7\text{eq}})$ agrees across all methods and with OpenMM-PLUMM (`+9.03 ± 0.37`
  kJ/mol, 3,751 ns/day):
  - `AcemdOPES`: `+9.25 ± 0.30` kJ/mol, 9,047 ns/day (921 kernels, 511 transitions, 0 `plumm check` errors);
  - `AcemdOPESExplore`: `+8.40 ± 0.27` kJ/mol, 11,512 ns/day (132 kernels, 714 transitions, 0 `plumm check` errors);
  - `AcemdMetadynamics(grid=True)`: `+8.82` kJ/mol asymptotic, 10,750 ns/day (12,500 hills, 0 `plumm check` errors);
  - `AcemdExtendedABF`: `+8.62` kJ/mol CZAR, 9,517 ns/day.

## Scope and limits

- `AcemdMetadynamics(grid=True)` shares OpenMM's requirement that all CVs be periodic or all nonperiodic, and raises if a
  CV leaves a nonperiodic grid domain at observation or deposition.
- `AcemdMultipleWalkers` runs in one Python process (concurrently across distinct GPUs or taking turns on a shared GPU).
- Checkpointing and restart persistence are not implemented for the ACEMD 5 backend: `save_checkpoint` and
  `load_checkpoint` raise `NotImplementedError`, `RESTART` and `RESTART=YES` in `read_plumed_acemd` raise `ValueError`,
  and sampler-level checkpoint bundles (`plumm.production`) are implemented for the OpenMM backend (`plumm.mpi`).
  Output tables (`COLVAR`, `KERNELS`, `HILLS`, `DELTAFS`, `EXCHANGES`, `REPLICA_INDEX`) and `.xtc` trajectories are
  opened exclusively so existing outputs are never silently overwritten.
