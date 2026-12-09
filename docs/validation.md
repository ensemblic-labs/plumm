# Validation

Environment: Python 3.12, OpenMM 8.6.1, CVPack 0.13.0, CUDA NVRTC 13.1. The
independent PLUMED reference executable is PLUMED 2.10.1, outside the `plumm`
conda environment; it is not a package or runtime dependency.

```bash
PLUMM_TEST_CUDA=1 PLUMM_TEST_PLUMED=1 python -m pytest -q
```

requests CUDA and PLUMED explicitly: a broken CUDA installation or a missing
PLUMED fails these tests rather than skipping them.

## Metadynamics, restraints and outputs

- Harmonic energy/forces with unit conversion match analytic values.
- Deposited stretched-Gaussian energy and force match independent analytic
  formulas; force also matches a central energy finite difference. Force
  tolerances account for spline interpolation.
- Periodic two-CV bias and its forces agree across the ±pi seam. Three-CV
  evaluation verifies that x varies fastest in the OpenMM table.
- Split integration chunks preserve the hill/report schedule and WT tempering.
- Stochastic restart restores positions and bias to within 1e-10 on Reference
  and CUDA; log values also match. Changed configuration and logs are rejected.
- The restrained oscillator's sampled bond length agrees with the roughly
  0.503 nm thermal expectation (a 0.3 nm unrestrained equilibrium bond).
- Vacuum alanine runs with CVPack phi/psi and finite energies on both tested
  platforms. The topology's atom names are checked against the CV indices.
- External PLUMED driver calculations match fixed-coordinate 1D distance and
  2D periodic-torsion HILLS/COLVAR data to 1e-6. The first 1D output rows match
  PLUMED's default numeric formatting exactly. Periodic values use the
  half-open interval, including +pi mapped to -pi.
- PLUMED `sum_hills` reads PLUMM's HILLS. 1D reconstructed free energies agree
  within 1e-10 and derivatives within 1e-9. The 2D FES export agrees with
  PLUMED's fields, periodic grid metadata, coordinates, energies, and derivatives
  within 1e-9.
- The `time deltaF` table format is byte-compared against a PLUMED PRINT of a
  scalar named `deltaF`. Separate tests check the estimator's basin volume and
  F_B−F_A sign. This does not establish sampling convergence.

PLUMM-specific tests use Reference and CUDA; OpenCL is not a validated PLUMM
target.

## OPES and OPES EXPLORE

- Prescribed 151-frame CV paths compare both OPES variants directly with
  PLUMED 2.10.1: nonperiodic distance with fixed widths and no compression,
  distance with shrinking widths and compression, and two periodic torsions
  with shrinking widths and compression, with defaults and with gamma,
  epsilon, cutoff and minimum widths overridden. KERNELS and every COLVAR
  diagnostic agree within `atol=rtol=1e-9`. Thermal energies are matched
  explicitly because PLUMED 2.10 uses the molar Boltzmann constant
  0.0083144621, while OpenMM uses a newer CODATA value.
- Further oracle cases combine fluctuation-based sigma, a delayed update
  start, a finite stop time and excluded CV boxes; OPES_METAD cases also
  include a harmonic bias in internal reweighting. They agree at the same
  tolerance.
- Native OpenMM bias energies/forces agree with direct KDE calculations;
  Cartesian forces also agree with energy finite differences on Reference
  and CUDA. Three-dimensional grids check axis ordering and forces. Periodic
  tests check merging across the seam and equal grid endpoints.
- A 250-deposition test compares incremental normalisation with a direct
  double sum, and cached grids with complete rebuilds. Repeated revisions
  do not add kernel deltas twice.
- Stochastic checkpoints restore kernels, grids, positions and output logs
  on Reference and CUDA, including empty-estimator checkpoints, checkpoints
  during adaptive warmup and after freezing. Changed bias parameters are
  rejected, and an OPES_METAD checkpoint cannot be loaded as OPESExplore.
- EXPLORE-specific tests confirm that changing reweighting factors changes
  diagnostics but leaves kernels, bandwidths, Zed and grids identical along
  the same CV path. They verify the initial pseudocount, sqrt(gamma) width
  scaling, absolute sigma floor, finite gamma requirement and initial-weight
  underflow rejection before attaching a force.
- FES tests compare against direct KDE evaluation, preserve `inf` at
  unexplored nodes, check bandwidth floors and the gamma scaling of the
  EXPLORE target. Scheduling tests check split step calls, first deposition,
  output schemas and unavailable basin mass.
- Native Reference/CUDA tests check sums of several additional force energies,
  logged total bias and kernel weights. Invalid or shared force groups, missing
  forces, excluded integration groups and unsupported EXPLORE extra biases are
  rejected. A CLI test checks freeze persistence through two restarts and
  unfreezing.

## Reweighting

- PLUMED `REWEIGHT_BIAS` log weights agree with the analysis loader at
  `atol=1e-10`, including the sum of OPES and additional restraint energies.
- Analysis checks recover an exact discrete unbiased distribution, nonuniform
  bin-volume corrections, weighted scalar/vector means and a manually
  calculated block jackknife. Large common log-weight offsets are stable;
  a log-weight difference of 1,000 retains a finite FES. Periodic wrapping,
  multidimensional export ordering, unsupported-bin infinities, missing-block
  uncertainties, explicit/automatic bias-column selection and CLI output
  are tested. Invalid data and excessive histogram sizes are rejected.

## Alanine dipeptide in water

A thermodynamic check of PLUMM OPES against two independent references, all started from one shared
equilibrated state:

- **PLUMED 2.10.1 `OPES_METAD`**, run through openmm-plumed v2.1
  (`scripts/build/build_openmm_plumed.sh`);
- **OpenMM's `app.Metadynamics`**, well-tempered.

PLUMM runs in two configurations:

- **`plumm-opes`:** the device bias with deposition driven from Python
  (`bias_backend="device"`).
- **`plumm-opes-device`:** everything on the device (`backend="device"`). This
  covers deposition inside the force and compensated incremental density
  updates.

System:

- Alanine dipeptide with Amber14 and TIP3P: 712 atoms (230 waters) in a 1.92 nm
  box from 1.0 nm padding.
- PME with a 0.9 nm cutoff and HBond constraints.
- Prepared with 200 ps of NPT, then run in NVT at 300 K.
- `LangevinMiddleIntegrator` with a 2 fs step and 1/ps friction.
- CUDA in mixed precision.
- CVs are φ and ψ.

| Method | Settings |
| --- | --- |
| PLUMM OPES (both) | `PACE=500 BARRIER=50 SIGMA=0.15 SIGMA_MIN=0.05`, Silverman bandwidth shrinking, 257² grid |
| PLUMED OPES_METAD | the same OPES parameters, `ARG=phi,psi` |
| OpenMM WT-MetaD | bias factor 10, height 1.2 kJ/mol, width 0.35 rad, frequency 500, 129² grid |

Every run is 5 ns, run serially on one GPU, and replica r uses seed 1000+r for
every method. The analysis discards the first 1 ns.

- **OPES runs:** all reweighted with exp(V/kT) from COLVAR using identical
  code. Within-run error comes from a 5-block jackknife.
- **MetaD:** uses the final bias, F = −V·γ/(γ−1).

The observable is ΔF = F(φ≥0) − F(φ<0). The table also reports the RMS
difference of F(φ) on 36 bins, restricted to bins below 20 kJ/mol. Errors are
standard errors over the replicas.

| Method | Replicas | ΔF, kJ/mol | Per-replica ΔF |
| --- | ---: | ---: | --- |
| PLUMM OPES, host deposition | 10 | 8.56 ± 0.15 | 8.70, 8.86, 7.91, 8.54, 7.80, 8.73, 8.88, 8.05, 8.96, 9.14 |
| PLUMM OPES, `backend="device"` | 10 | 8.64 ± 0.23 | 9.48, 8.72, 9.05, 9.14, 9.19, 7.96, 8.10, 8.37, 7.21, 9.24 |
| PLUMED OPES_METAD | 10 | 8.61 ± 0.15 | 7.59, 8.91, 8.78, 8.86, 7.98, 9.12, 8.90, 8.96, 8.55, 8.45 |
| OpenMM WT-MetaD | 5 | 8.68 ± 0.50 | 8.63, 8.62, 9.72, 6.88, 9.53 |
| PLUMM OPES, 4 walkers ([below](#multiple-walkers)) | 5 | 8.63 ± 0.13 | 8.62, 8.39, 8.56, 9.12, 8.48 |
| PLUMM eABF ([below](#extended-system-abf)) | 10 | 8.69 ± 0.60 | 7.41, 8.83, 8.02, 9.05, 8.94, 4.94, 8.09, 12.42, 9.58, 9.57 |

| Comparison | ΔF difference | Combined SEM | z | F(φ) RMS difference |
| --- | ---: | ---: | ---: | ---: |
| PLUMM host − PLUMED | −0.05 | 0.21 | −0.24 | 0.24 kJ/mol |
| PLUMM device − PLUMED | 0.04 | 0.27 | 0.13 | 0.18 kJ/mol |
| PLUMM host − PLUMM device | −0.09 | 0.27 | −0.32 | 0.22 kJ/mol |
| PLUMM host − OpenMM | −0.12 | 0.52 | −0.23 | 0.51 kJ/mol |
| PLUMM device − OpenMM | −0.03 | 0.55 | −0.06 | 0.45 kJ/mol |
| PLUMED − OpenMM | −0.07 | 0.53 | −0.13 | 0.44 kJ/mol |

![F(φ) and ΔF for every method](figures/alanine-fes.png)

All methods agree within statistical error. Every |z| ≤ 0.32, and F(φ) agrees
within 0.18–0.51 kJ/mol RMS. Both PLUMM configurations agree with PLUMED given
the same OPES parameters (0.18–0.24 kJ/mol RMS).

**Host and device deposition.** With `DeterministicForces=true`, the two PLUMM
configurations produce bitwise-identical KERNELS rows (CVs, widths, heights,
log-weights) for 27 depositions; they then differ by one unit in the last place
of one height, from the device's `exp` against NumPy's, and the trajectories
diverge chaotically from there. Without deterministic forces, two identical
host runs already differ at the first deposition. The two configurations run
the same algorithm; their estimates differ only statistically.

Speeds on a GTX 1650: PLUMM about 1,655 ns/day with either configuration,
PLUMED (openmm-plumed) about 1,120 ns/day, OpenMM about 1,340 ns/day.

The OPES comparison is between estimators with the same parameters, not bit
for bit; the bit-level equivalence with PLUMED is covered by the
prescribed-path tests above.

### Multiple walkers

`plumm-opes-walkers` runs four walkers sharing one OPES
bias through `MultipleWalkers` ([walkers.md](walkers.md)), with the same OPES
parameters as `plumm-opes` (`bias_backend="device"`, deposition from Python).

- **Runs.** 5 replicas, each 4 walkers × 2.5 ns from the shared equilibrated
  state. Walker w of replica r uses seed 5000+10r+w, so none of them repeats a
  single-walker trajectory. Each replica is 10 ns in all, against 5 ns for the
  single-bias methods.
- **Analysis.** Each walker's first 1 ns is discarded, as for the other
  methods. All walkers carry the same bias, so the remaining 4 × 1.5 ns pool
  into one reweighting with exp(V/kT); the jackknife blocks run over the
  concatenation in walker order.

| Comparison | ΔF difference, kJ/mol | Combined SEM | z | F(φ) RMS difference |
| --- | ---: | ---: | ---: | ---: |
| Walkers − PLUMED | 0.02 | 0.20 | 0.12 | 0.21 kJ/mol |
| Walkers − PLUMM host (one bias) | 0.08 | 0.20 | 0.39 | 0.25 kJ/mol |
| Walkers − PLUMM device | −0.01 | 0.26 | −0.04 | 0.24 kJ/mol |
| Walkers − OpenMM | −0.04 | 0.52 | −0.08 | 0.45 kJ/mol |

The shared-bias estimate, 8.63 ± 0.13 kJ/mol, agrees with every single-bias
method (|z| ≤ 0.39). The walkers ran at 404 ns/day each, 1,615 ns/day
aggregate, in line with the [walker benchmark](walkers.md#throughput).

### Extended-system ABF

`plumm-eabf` runs `ExtendedABF` ([abf.md](abf.md))
on φ and ψ with `backend="device"`.

- **Settings.** 36 × 36 bins of 10° (the F(φ) bin edges), κ = 500
  kJ/mol/rad², and DRR's defaults τ = 0.5 ps, friction 8/ps and
  `FULLSAMPLES` = 500.
- **Runs.** 10 replicas of 5 ns, with seeds 1000+r as for the other methods.
- **Estimator.** eABF does not reweight. Each replica's CZAR gradient,
  accumulated over the whole run, is integrated by least squares over the
  sampled bins. F(φ) is then −kT ln Σ_ψ exp(−F(φ,ψ)/kT).

| Comparison | ΔF difference, kJ/mol | Combined SEM | z | F(φ) RMS difference |
| --- | ---: | ---: | ---: | ---: |
| eABF − PLUMED | 0.08 | 0.62 | 0.12 | 0.22 kJ/mol |
| eABF − PLUMM host OPES | 0.13 | 0.62 | 0.21 | 0.24 kJ/mol |
| eABF − PLUMM device OPES | 0.04 | 0.64 | 0.06 | 0.22 kJ/mol |
| eABF − OpenMM | 0.01 | 0.78 | 0.01 | 0.56 kJ/mol |

- **Agreement.** eABF agrees with every estimate in ΔF (|z| ≤ 0.21) and in
  F(φ) (0.22–0.56 kJ/mol RMS).
- **Scatter.** Its replica scatter is four times OPES's at the same length
  (SEM 0.60 against 0.15), with two outliers at 4.94 and 12.42 kJ/mol.
  - **Not undersampling.** Every replica sampled 986–1,054 of the 1,296
    bins, put 19–34% of its samples at φ ≥ 0, and switched basin 44–149
    times.
  - **The integration.** The scatter comes from integrating a noisy 2D
    gradient field. Sparse bins near the barriers carry noisy CZAR
    log-derivative terms, which shift a whole basin.
  - **Weighting check.** Weighting the least-squares equations by sample
    counts (√min(n_a, n_b)) narrows the spread to ±0.42 kJ/mol but moves the
    mean to 9.06. The validation keeps the standard unweighted integration,
    as Colvars' `abf_integrate` does, rather than choosing a scheme from
    these results.
- **Speed.** These runs averaged 1,607 ns/day, against 1,917 ns/day unbiased
  on the same GPU ([throughput](abf.md#throughput)).

### Umbrella sampling cross-check

Umbrella sampling, with no adaptive bias at all, gives a fourth independent
estimate. It uses the
same system and the same φ torsion:

- **Starting configurations.** A `MovingRestraint` (κ = 500 kJ/mol/rad², 10 ps
  per 10°) dragged φ once around the circle, saving a configuration at each of
  36 window centers. φ stayed within 14° of the moving center throughout, and
  the work around the closed loop was −0.6 kJ/mol.
- **Windows.** Each ran a `HarmonicRestraint` (κ = 300 kJ/mol/rad²) for
  100 ps of equilibration, then 1 ns, logged every 0.2 ps.
- **Analysis.** MBAR, with errors from a 10-block-per-window bootstrap. WHAM
  on 1° bins agrees with MBAR within 0.015 kJ/mol where F < 20 kJ/mol.

| Estimate | ΔF, kJ/mol | z vs umbrella | F(φ) RMS vs umbrella |
| --- | ---: | ---: | ---: |
| Umbrella sampling, MBAR | 8.11 ± 0.25 | | |
| PLUMM OPES, host deposition | 8.56 ± 0.15 | −1.51 | 0.35 kJ/mol |
| PLUMM OPES, `backend="device"` | 8.64 ± 0.23 | −1.56 | 0.37 kJ/mol |
| PLUMED OPES_METAD | 8.61 ± 0.15 | −1.67 | 0.33 kJ/mol |
| OpenMM WT-MetaD | 8.68 ± 0.50 | −1.00 | 0.51 kJ/mol |
| PLUMM OPES, 4 walkers | 8.63 ± 0.13 | −1.83 | 0.30 kJ/mol |
| PLUMM eABF | 8.69 ± 0.60 | −0.88 | 0.39 kJ/mol |

The umbrella profile (dashed in the figure) agrees with the adaptive methods
within 0.30–0.51 kJ/mol RMS over the populated bins. Its ΔF is 0.5 kJ/mol
lower than all six adaptive estimates, 0.9–1.8 combined standard errors.
That is a single umbrella run whose error comes from a within-window
bootstrap, which can understate errors when slow orthogonal motions (here ψ)
are correlated beyond a 100 ps block. It is consistent, but not a tighter test
than the OPES replicas.
