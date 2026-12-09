# Stacked biases and multithermal OPES

Two pieces for OneOPES-style setups (Rizzi et al., JCTC 2023): several biases
on one replica, and PLUMED's `OPES_EXPANDED` with `ECV_MULTITHERMAL`.

## Several biases on one Simulation

`BiasStack` drives one Simulation with several PLUMM biases, as several bias
actions in one `plumed.dat`:

```python
from plumm import BiasStack, OPESExplore, OPESExpanded, MultiThermal

multithermal = OPESExpanded(system, MultiThermal(temp_max=600), pace=50, output_dir="out/opesX")
leading = OPESExplore(system, [psi], barrier=50, pace=5000, output_dir="out/opes")
extra = OPESExplore(system, [d1], barrier=3, pace=10000, output_dir="out/opes1", label="opes1")
stack = BiasStack([multithermal, leading, extra])
# Create the Simulation afterwards.
stack.step(simulation, 1_000_000)
```

- **Schedules.** Each bias keeps its own pace and report interval. `step`
  integrates to the next event of any of them; each bias due there then
  processes its events in list order, as PLUMED updates its actions in input
  order once all of them have been calculated.
- **Energies.** Every bias sees only its own energy, as in PLUMED (OPES's
  `extra_biases` aside); the forces of all act together.
- **Stackable:** `Metadynamics`, `OPES`, `OPESExplore` and `OPESExpanded`, on
  the host or device backends. Each needs its own `output_dir`. A stacked bias
  must be advanced only through the stack.
- **Checkpoints.** `save_checkpoint`/`load_checkpoint` bundle every bias's
  checkpoint and one Context checkpoint for all of them; restarts are exact.
- **Replica exchange.** A `BiasStack` can be a replica's bias in
  `ReplicaExchange`, with the same exchange order (`bias_order`).

## OPES_EXPANDED with ECV_MULTITHERMAL

`OPESExpanded(system, MultiThermal(...))` biases the potential energy U so
that the simulation, at `temperature`, samples a range of temperatures with
equal weight:

    V(U) = -kT log[(1/N) Σ_i exp(-(β_i-β) U + ΔF_i/kT)]

- **Temperatures.** `MultiThermal(temp_max, temp_min=None, temp_steps=None,
  temperatures=None, geometric=True)` follows `ECV_MULTITHERMAL`: `TEMP_MIN`
  defaults to the simulation temperature, the spacing is geometric in inverse
  temperature unless `geometric=False` (`NO_GEOM_SPACING`), and without
  `temp_steps` the number of temperatures is estimated from the energies seen
  during the observation steps, from where the effective sample size of the
  reweighted observations halves.
- **Updates.** As `OPES_EXPANDED`: no bias for `observation_steps` updates (in
  units of `pace`, default 100), which then set the initial ΔF_i; afterwards
  ΔF_i and c(t) are updated every `pace` steps. The first update call is
  skipped, as PLUMED's.
- **The energy.** U is the potential energy without PLUMM's biases (PLUMED's
  `ENERGY`). The System's forces with energy (all but those named `PLUMM ...`,
  barostats, thermostats and `CMMotionRemover`) move into the bias's
  `CustomCVForce`, whose energy is U + V(U), so OpenMM scales their forces by
  1 + dV/dU with any integrator. Python references to those forces must not be
  used afterwards. When the System has constraints that OpenMM's CCMA solver
  takes (a bond whose two atoms each have another constraint, as with
  all-bonds constraints), a zero-strength copy of the `HarmonicAngleForce`
  terms stays in the System, named `PLUMM <label> (constraint angles)`: CCMA
  builds its coupling matrix from the System's angle terms, and without them it
  needs twice the iterations each step (three small kernels and, every fourth,
  a host sync per iteration: about a third of the step time of a protein with
  all bonds constrained).
- **Backends.** `backend="host"` (default) holds the forces in a
  `CustomCVForce`, whose expression OpenMM evaluates on the host every step:
  the energies are downloaded and the GPU waits. `backend="device"` (needs the
  native backend) uses the compiled `ExpandedEnergyForce` instead: the forces
  run in a linked inner Context driven as OpenMM's force evaluation is, except
  that its energy buffer is summed on the device; one work group computes
  V(U) and dV/dU as PLUMED's `calculate()` (shifting by the largest exponent)
  and adds U + V and the scaled forces, with no transfer to the host per step.
  The updates every pace read U back once. At the same positions and ΔF the
  two backends agree to 1e-9 in energy (CUDA mixed precision: forces to
  1e-7 relative), with PME too.
- **Speed** (alanine dipeptide in water with
  PME, GTX 1650 Ti, mixed precision; OPES on φ/ψ on the device backend;
  OPESExpanded with `MultiThermal(temp_max=600)`, pace 50), in ns/day:

  | Case | host backend | device backend |
  | --- | ---: | ---: |
  | unbiased | 1906 | 1913 |
  | OPES | 1676 (0.88) | 1685 (0.88) |
  | OPESExpanded | 738 (0.39) | 1308 (0.68) |
  | OPES + OPESExpanded stack | 647 (0.34) | 1093 (0.57) |

  The device backend is 1.8× faster than the host one, and is the faster choice
  on GPUs. The inner Context takes no integration steps, where OpenMM reorders
  atoms for locality, so the kernel reorders it before each evaluation (with
  OpenMM's own heuristics); without it, solvated chignolin's inner nonbonded
  kernel would take 2.7 times as long once the water has moved. What it costs
  comes from the inner Context's separate force evaluation (its own neighbour
  list and kernel launches) and the update every 50 steps.

  Trypsin–benzamidine OneOPES (47k atoms, NPT, all-bonds constraints, 2 fs; one
  replica, one process, RTX 5080, mixed precision; every biased case has the
  funnel and RMSD walls), as a fraction of unbiased on the same host:

  | Case | Fraction of unbiased |
  | --- | ---: |
  | walls | 0.86 |
  | walls + OPES on d1.z, radius | 0.82 |
  | walls + OPESExpanded | 0.74 |
  | replica 4 (OPESExpanded + 4 OPES Explore) | 0.64 |

  The multithermal cost is mainly the inner nonbonded kernel computing
  energies every step (U is needed for dV/dU), which OpenMM's own step skips.
- **Expression (host backend).** V is evaluated with a shift by the dominant temperature's
  term at the energy of the last update, refreshed every pace (PLUMED shifts
  by the largest term at every step; a `max()` over the temperatures would make
  OpenMM's symbolic derivatives grow with their cube). With an estimated number
  of temperatures the expression has `max_temperatures` slots (default 100).
- **Outputs.** `COLVAR` (time, U and the bias before each update) and
  `DELTAFS` (PLUMED's `FILE`: time, c(t) and ΔF per temperature, in PLUMED's
  format, at initialization and every `print_stride` updates).

### Validation

`tests/test_expanded.py`:

- against PLUMED 2.10.1 (`PLUMM_TEST_PLUMED=1`), driven through its C API on a
  prescribed energy sequence (`tests/oracles/plumed_energy_driver.c`): the
  estimated temperatures, `TEMP_STEPS` with linear spacing, `TEMP_SET_ALL` and
  `OBSERVATION_STEPS=1`. The DELTAFS files agree field for field (rows to
  1e-12) and the bias at every step to 2e-12 kJ/mol;
- energy and forces, on both backends and on Reference and CUDA: the
  force's energy is U + V(U) and its forces are (1 + dV/dU) times the
  unbiased ones; the device backend matches the host one at the same positions
  and ΔF with PME and charges;
- chunking and checkpoints before and after initialization, alone and in a
  stack, are exact.

### OneOPES on alanine dipeptide

The authors' alanine OneOPES setup
(github.com/valeriorizzi/OneOPES @4907e3e: alanine in vacuum, 8 replicas
exchanging every 500 steps; OPES Explore on ψ in every replica, weak Explore
biases on d1–d3 in replicas 1–7, multithermal OPES_EXPANDED up to 600 K in
replicas 4–7) is run in GROMACS 2024.3 + PLUMED 2.10.1 and in PLUMM (`BiasStack` per
replica, `ReplicaExchange(bias_order="plumed")`, CPU platform). Ten
independent 20 ns runs per engine (the authors run 50 ns); ΔF along φ of
replica 0, reweighted as the authors' `FES_from_Reweighting.py` (first 10%
discarded), against the ΔF of the authors' reference FES
(`Alanine/fes_phi_ideal.dat`), 8.89 kJ/mol:

| | GROMACS + PLUMED | PLUMM |
| --- | --- | --- |
| ΔF (kJ/mol) | 8.09 ± 0.17 | 8.76 ± 0.25 |
| acceptance 0–1 … 6–7 | 0.755 0.741 0.737 0.370 0.727 0.732 0.741 | 0.742 0.729 0.729 0.360 0.739 0.727 0.743 |

Acceptances agree pair by pair within about 2σ (SEM 0.003–0.01), including
the drop between replicas 3 and 4, where the multithermal bias starts. PLUMM's
ΔF agrees with the reference (0.5σ); GROMACS + PLUMED's is 0.8 kJ/mol below
it (4.8σ), and the two engines differ by 0.7 ± 0.3 kJ/mol. The difference
holds from about 5 ns on rather than shrinking with time; its cause is not
known.

The reference needs two settings: PLUMED 2.10.1 turns the potential energy of
single-precision GROMACS into NaN (`ENERGY`; patch in
`scripts/build/patches/plumed-2.10.1-float-energy.patch`, used through
`PLUMM_ONEOPES_PLUMED_KERNEL`), and GROMACS 2024.3 computes energies for
PLUMED only with `nstcalcenergy = 1`. OpenMM's energy is shifted by GROMACS's
constant reaction-field exclusion correction (−107.29 kJ/mol) so both engines
bias the same U.

### OneOPES on chignolin

The authors' chignolin OneOPES inputs (Chignolin/OneOPES_MultiCV: CHARMM22* in
1907 TIP3P waters, 340 K, 8 replicas exchanging every 10000 steps) translate
replica by replica into `BiasStack`s with `read_plumed` (GROUP, CENTER, RMSD,
GYRATION, COORDINATION, CONTACTMAP + COMBINE, ENERGY, ECV_MULTITHERMAL,
OPES_EXPANDED and OPES_METAD_EXPLORE). On the starting configuration the five
translated CVs (rmsd_ca, rg, bubble, cNC, hlda) agree with PLUMED's driver to
2e-13.

On a GTX 1650 Ti (CUDA, mixed precision) the 8 replicas, taking turns on the
GPU, run at 36 ns/day each; unbiased replicas taking turns would run at 49.
Alone, a replica runs at 374 (hlda only), 325 (with bubble, cNC, rg) and
267 ns/day (with the multithermal bias), against 390 unbiased.
