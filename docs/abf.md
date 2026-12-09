# Extended-system ABF (eABF)

`ExtendedABF` is adaptive biasing force on extended coordinates, with the
corrected z-averaged restraint (CZAR) estimator. It reproduces PLUMED's `DRR`
action (module `drr`), step for step.

```python
import math
import cvpack
from plumm import ExtendedABF, Variable

phi = Variable(cvpack.Torsion(*phi_atoms, pbc=True, name="phi"), None, -math.pi, math.pi, 37)  # 36 bins
psi = Variable(cvpack.Torsion(*psi_atoms, pbc=True, name="psi"), None, -math.pi, math.pi, 37)
abf = ExtendedABF(system, [phi, psi], temperature=300, kappa=500, tau=0.5, friction=8.0,
                  full_samples=500, output_interval=50_000, output_dir="outputs/eabf", backend="device")
simulation = ...                                   # created after the bias, with a fixed step size
abf.step(simulation, 2_500_000)
centers, free = abf.free_energy()                  # CZAR, integrated; NaN in unsampled bins
abf.close()
```

## Method

Each CV s_i is coupled by a spring 0.5·κ_i·(s_i − λ_i)² to a fictitious
coordinate λ_i, which follows its own Langevin dynamics with mass
κ_i·τ_i²/(4π²). ABF acts on the λs:

- **ABF bias force.** It is −(mean spring force in λ's bin), applied to λ.
- **Ramp.** The bias is scaled by min(max(2n/`full_samples` − 1, 0),
  `max_factor`), where n is that bin's sample count. It switches on at
  `full_samples`/2 samples and reaches full strength at `full_samples`.
- **CZAR estimator.** The gradient of the free energy of the physical CVs is
  dA/dz = −⟨κ(z − λ)⟩_z − kT·d ln ρ(z)/dz, from the spring forces and the
  histogram binned by the CV z. Unlike the naive estimator (the ABF bins
  of λ), it does not depend on how tightly the spring couples λ to z.

**Order of operations at each step n** (DRR's `calculate`, then `update`):

1. The spring acts on the atoms at λ_n.
2. The ABF sample is stored at λ_n's bin and the CZAR sample at the CV's bin,
   giving the ramped bias force.
3. λ moves to its value for step n+1 by leapfrog with DRR's split thermostat:
   a half kick, two half-step Ornstein–Uhlenbeck updates, a half kick, then
   the drift. Spring, bias and wall forces all enter the kicks.

| Parameter | DRR keyword | Default |
| --- | --- | --- |
| `bins` (per CV) | `GRID_BIN`, on [`Variable.minimum`, `Variable.maximum`] | `grid_points` − 1 |
| `kappa` (kJ/mol/unit²) | `KAPPA` | kT_ext/bin width² |
| `tau` (ps) | `TAU` | 0.5 |
| `friction` (1/ps) | `FRICTION` | 8 |
| `extended_temperature` (K) | `EXTTEMP` | `temperature` |
| `full_samples`, `max_factor` | `FULLSAMPLES`, `MAXFACTOR` | 500, 1 |
| `extended_walls`, `extended_wall_kappa` | `LOWER_WALLS`/`UPPER_WALLS` on `<label>.<cv>_fict` | none |
| `output_interval` | `OUTPUTFREQ` with `TEXTOUTPUT` | none |

- **Variables.** `Variable.sigma` is unused and may be None; then give
  `grid_points`. The grids span each Variable's [minimum, maximum], and samples
  outside them are not stored.
- **Walls.** For a bounded CV, `extended_walls` keeps λ inside the grid. Each
  wall adds `extended_wall_kappa`·(λ − at)² beyond it, as PLUMED's walls on
  the `_fict` component. Walls on the CV itself are ordinary PLUMM `UpperWall`
  and `LowerWall` forces.

## Backends

- **`backend="host"`** (the default, needs no compiled plugin). A
  `CustomCVForce` applies the spring with λ as global parameters, and Python
  processes every step: it reads the CVs, updates λ, then advances one step.
  It is exact but slow, intended as a reference and for small systems.
- **`backend="device"`.** The compiled `CVBiasForce` processes each step at
  its first force evaluation, without the host.
  - The same scalar code (`native/include/PlummExtendedLogic.inc`) runs as a
    single GPU thread, or as C++ on the Reference platform. It updates λ and
    accumulates the ABF and CZAR grids, which stay on the device.
  - Python stops only at `report_interval` and `output_interval` steps and
    at the end of each `step()` call.
  - It supports the CVs of the [native backend](native.md), and 1–3 of them.

Both backends draw the thermostat's normal deviates from a counter-based
generator (splitmix64 of the seed, step and index, with Box–Muller):

- **Chunking and checkpoints.** A run gives the same numbers however it is
  split into `step()` calls, and restarts exactly from checkpoints.
- **Host and device.** The Reference platform reproduces the host backend to
  rounding.

Each integration step is processed exactly once, including the last step of
a `step()` call. Repeated force evaluations within a step, for example from
`getState`, reuse that step's λ.

## Outputs and analysis

- **`COLVAR`**, every `report_interval` steps. It holds `time`, the CVs, then
  `<label>.bias` (the spring energy) and, per CV, `_fict` (λ), `_vfict`,
  `_biasforce` and `_springforce`. These are PLUMED's component names and
  values, and the files compare row by row.
- **DRR `TEXTOUTPUT` files**, every `output_interval` steps.
  - The files are `<label>.abf.grad`, `.abf.count`, `.czar.grad`,
    `.czar.count`, `.zgrad` and `.zcount`. For one CV there are also
    `.abf.pmf` and `.czar.pmf`.
  - As in DRR, each file at step n holds the samples of steps 0 to n−1.
    `write_gradients(prefix)` writes them at any time.
  - The format is DRR's, so `abf_integrate` from Colvars can read them.
- **In Python.**
  - `gradients(estimator)` returns the gradient per bin for `"czar"`, `"abf"`
    or `"z"` (the mean spring force by CV bin).
  - `counts(estimator)` returns the matching sample counts.
  - `free_energy(estimator)` integrates the gradient over the sampled bins.
- **`plumm.abf.read_gradients(prefix)`** reads these files, from PLUMM or from
  PLUMED, and `integrate_gradient` integrates them. The integration is least
  squares over neighbouring sampled bins (the trapezoid rule in one
  dimension), wrapping periodic CVs. F is shifted to a minimum of zero and is
  NaN in unsampled bins.
- **Checkpoints.** `save_checkpoint(simulation, path)` and `load_checkpoint`
  work as for the other biases. They store the λ state, both grids and the
  OpenMM checkpoint, and check the logs.

## Limits

- **Classic ABF is not implemented.** That method needs the CV's inverse
  gradients; only the extended-system variant is. PLUMED has no classic ABF
  either.
- **Not reproduced from DRR:** the UI estimator, `EXTERNAL_FORCE` (egABF),
  `REFLECTINGWALL`, separate `ZGRID_*` grids, and `.drrstate` restart files.
- **One walker per bias.** `MultipleWalkers` does not support `ExtendedABF`.
  DRR's multiple-replica mode only suffixes file names.
- **No bias grid.** A device eABF force carries no grid bias, so it cannot be
  combined with OPES or metadynamics in one force. Add those as separate
  biases.

## Throughput

Measured on one GTX 1650 (CUDA, mixed precision).

- **Runs.** Each case ran in a fresh process. The figures are medians of 2
  repeats.
  - Alanine: 50,000 steps after 5,000 warm-up steps.
  - Villin: 10,000 steps after 2,000.
  - The host backend ran 1/20 of the steps.
- **Settings.** eABF used 36 bins per CV with κ = 500. OPES used
  `backend="device"` with `PACE`=500.

| ns/day (relative to unbiased) | Alanine in water, φ/ψ (712 atoms) | Villin in water, one φ/ψ pair (33,305 atoms) |
| --- | ---: | ---: |
| Unbiased | 1,917 | 90.6 |
| OPES, `backend="device"` | 1,683 (87.8%) | 90.1 (99.5%) |
| eABF, `backend="device"` | 1,621 (84.6%) | 89.6 (98.9%) |
| eABF, `backend="host"` | 590 (30.8%) | 64.4 (71.1%) |

- **Device eABF costs about as much as device OPES.** Its own cost per step
  is two small launches: the single-thread step kernel and the force
  accumulation. That matters only for a system as small as alanine.
- **The host backend.** It reads the CVs and sets λ from Python at every
  step, so it is a reference rather than a production path.
- **MPS.** CUDA MPS was running during these measurements; it affects only
  several processes sharing the GPU.

## Free energy: alanine dipeptide

10 replicas of 5 ns on φ/ψ, run with device eABF and integrated from the CZAR
gradient ([details](validation.md#extended-system-abf)).

- **ΔF agrees.** F(φ≥0) − F(φ<0) = 8.69 ± 0.60 kJ/mol. The OPES references
  give 8.56 ± 0.15 (PLUMM) and 8.61 ± 0.15 (PLUMED), and well-tempered
  metadynamics 8.68 ± 0.50.
- **F(φ) agrees.** The profiles match within 0.22–0.56 kJ/mol RMS.
- **The estimate is noisier.** Per-replica ΔF scatters four times more than
  OPES's at the same simulation length. This comes from integrating a noisy
  2D gradient, not from sampling.

## Validation

- **Against PLUMED 2.10.1 DRR** (`tests/test_abf_plumed.py`), with
  `plumed driver` on prescribed paths and `FRICTION=0`, so that the extended
  dynamics are deterministic. Three cases, each on both backends (Reference
  and CUDA):
  - a 1D distance with κ, τ, `FULLSAMPLES` and `MAXFACTOR` set, and walls
    on λ;
  - a periodic torsion crossing ±π, with the default κ and an extended
    temperature;
  - 2D torsions with per-CV κ, τ and `MAXFACTOR`.

  What agrees:
  - every step's COLVAR: λ, its velocity, the bias and spring forces, and
    the energy, to 1e-9;
  - the atom forces, to 1e-7, the precision of PLUMED's force dump;
  - the gradient, count and pmf files, to their printed precision;
  - PLUMED's own files, read with `read_gradients`, integrate as PLUMM's do.

  The temperatures are rescaled to PLUMED's kT, since PLUMED's Boltzmann
  constant differs in the eighth digit.
  These tests need a PLUMED built with the module, which is off by default:
  `./configure --enable-modules=drr --enable-boost_serialization` (with Boost
  serialization installed).
- **Engine tests** (`tests/test_abf.py`):
  - runs split into chunks, and runs restored from checkpoints, are
    bit-identical (host, and device on Reference and CUDA);
  - the device matches the host to rounding;
  - λ's thermostat gives ⟨(λ−s)²⟩ = kT/κ and ⟨v²⟩ = kT/m;
  - integration recovers known 1D and 2D profiles;
  - on a two-particle double well, CZAR recovers F(r) = U(r) − 2kT ln r.
