# Restraints, walls, moving restraints and umbrella sampling

All of these are OpenMM `CustomCVForce`s on CVPack variables, built before the
`Simulation`, in their own force group. Static restraints and walls also take
`backend="device"` (native backend): the same expression evaluated on the
platform by a `CVBiasForce` (its analytic bias), without the host round trip
of `CustomCVForce`, which reads the CV on the host every step. On
trypsin–benzamidine (47369 atoms, GTX 1650 Ti), its four walls (funnel,
two on the depth, RMSD) cost 25% as `CustomCVForce`s and 4% on the device. Units are the CV's (nm, radians, ...)
and kJ/mol. For periodic CVs, displacements use the minimum image, as PLUMED's
`difference`.

## Static restraints and walls

- `HarmonicRestraint(system, variable, center, k)`: `0.5·k·(s−center)²`
  (PLUMED `RESTRAINT` with `KAPPA=k`).
- `UpperWall(system, variable, at, kappa, exp=2, eps=1, offset=0)`: PLUMED
  `UPPER_WALLS`, `kappa·((s−at+offset)/eps)^exp` where `s−at+offset > 0`, else 0.
- `LowerWall(...)`: PLUMED `LOWER_WALLS`, `kappa·(−(s−at−offset)/eps)^exp`
  where `s−at−offset < 0`, else 0 (never negative, as in PLUMED).
- `combine_walls(system, walls, backend)`: one force for walls built with
  `system=None`, its energy the sum of theirs, each CV evaluated once. Separate
  walls each evaluate their CV and launch their own kernels in turn (a wall on
  a `FittedFrame` CV aligns the template every time); `read_plumed` combines
  every wall of an input this way. The walls' `force` is the shared one.

Advance with ordinary `Simulation.step()`. `COLVARReporter` logs the CV and
the bias (PLUMED `PRINT` format). Walls passed in OPES's `extra_biases` are
included in its reweighting, like PLUMED's `EXTRA_BIAS`. They cannot be
combined with `backend="device"`, whose device-resident deposition cannot see
other forces' energies; use `bias_backend="device"` instead.

## Moving restraints

`MovingRestraint(system, variables, steps, at, kappa, verse=None)` follows
PLUMED `MOVINGRESTRAINT`. `steps` are increasing step numbers; `at` and
`kappa` have one entry per step, each with one value per CV. Between scheduled
steps, both are interpolated linearly in the step number, centers along the
minimum image (the reported `_cntr` is left unwrapped, as in PLUMED). Before the
first and after the last scheduled step they are constant. `verse` per CV is
`"B"` (both sides), `"U"` (acts above the center only) or `"L"` (below only).

`restraint.step(simulation, steps)` advances the simulation:

- **Inside the schedule** it sets the OpenMM parameters and reads the CVs at
  the start of every step. From these it accumulates the work exactly as
  PLUMED does, trapezoidally in the center and the force constant:
  `W += ½(f_old+f)(a−a_old) + ½(∂V/∂k_old+∂V/∂k)(k−k_old)`.
- **Outside the schedule** the parameters are fixed and the work cannot
  change, so it integrates in chunks.
- **Output:** `colvar=` writes PLUMED's components every `report_interval`
  steps: `bias`, `force2`, per-CV `_cntr`, `_work` and `_kappa`, and the total
  `work`. `restraint.work` and `restraint.total_work` hold the work.
- **The last step.** The step a `step()` call stops on is evaluated once: by
  the next `step()`, or by `total_work` or `close()` at the configuration the
  Simulation stands on, as PLUMED evaluates an MD run's last step. So
  `step(100)` and a hundred `step(1)` give the same work and COLVAR.
- **Checkpoints:** not supported.

**Intentional differences from PLUMED 2.10** (only for `VERSE=U/L`, on steps
where a one-sided restraint is off):

- **Forces.** PLUMED never resets a bias's output forces. It therefore keeps
  applying the restraint's last force while reporting zero energy. PLUMM
  applies no force, consistent with the energy.
- **`_kappa`.** PLUMED leaves it at its last printed value; PLUMM reports the
  current constant.
- **Total `work`.** PLUMED drops the inactive CV's accumulated work from it, so
  the total no longer equals the sum of the per-CV works; PLUMM reports the sum.

## Umbrella analysis (MBAR and WHAM)

`plumm.umbrella` combines harmonic windows:

```python
from plumm.umbrella import UmbrellaAnalysis, UmbrellaWindow
windows = [UmbrellaWindow.from_colvar(f"w{i:02d}/COLVAR", "phi", center, 300.0, discard=100.0)
           for i, center in enumerate(centers)]
analysis = UmbrellaAnalysis(windows, [phi_variable], temperature=300)
fes = analysis.fes(np.linspace(-np.pi, np.pi, 37), method="mbar", bootstrap=50, blocks=10)
fes.write("FES")
delta_f = analysis.delta_f([(-np.pi, 0)], [(0, np.pi)])
```

- **MBAR** (`plumm.umbrella.mbar`) solves for the window free energies by
  minimising the convex MBAR objective (Shirts and Chodera, 2008) with
  trust-region Newton steps and the exact Hessian. The unbiased FES is then the
  weighted histogram of all pooled samples. It is binless, so bins only
  display the result.
- **WHAM** (`plumm.umbrella.wham`) is the standard self-consistent histogram
  iteration. It uses only the samples inside the bin range and evaluates each
  bias at bin centers. That discretisation costs accuracy in steep,
  sparsely sampled bins (about 0.2 kJ/mol in the double-well test below); MBAR
  avoids it.
- **Errors** come from a block bootstrap: `blocks` contiguous blocks per window
  are resampled with replacement, which respects time correlation within
  blocks. Standard errors are reported per bin (each resample is shifted to
  zero minimum, like the estimate).
- **Memory.** The pooled samples are not subsampled automatically. MBAR holds
  a windows × samples matrix, so subsample by roughly the correlation time
  (`stride`).

The CLI covers one CV: `plumm umbrella --cvs NAME --window COLVAR CENTER KAPPA
... --grid-min --grid-max --bins [--period] [--estimator mbar|wham]
[--bootstrap N --blocks B]`. It writes `FES` and `summary.json`.

## Validation

- **Walls against PLUMED 2.10.1** (`plumed driver` on prescribed trajectories,
  `tests/test_restraints_plumed.py`). The cases are a distance and a torsion
  crossing ±π, with an upper and a lower wall at several offsets, epsilons and
  exponents. Energies agree to 1e-11 relative, `force2` too, and atomic forces
  (`--dump-forces`) to 1e-7 kJ/mol/nm.
- **Moving restraint against PLUMED.** The cases are a distance with
  `VERSE=B` and `U`, and a torsion whose center moves through ±π, over a
  three-point schedule. Every printed component agrees at PRINT's `%f`
  precision: bias, `force2`, `_cntr`, `_work`, `_kappa` and total work.
  Atomic forces agree to 1e-7, except for the PLUMED differences above, which
  the test asserts explicitly.
- **MBAR and WHAM against exact answers** (`tests/test_umbrella.py`), with
  windows sampled exactly by inverse transform from known potentials:
  - **Systems:** a 1D double well (17 windows) and a periodic cosine potential
    (12 windows across ±π).
  - **Window free energies:** over 8 seeds the MBAR mean error is at most
    0.012 kT, consistent with zero; the per-window spread is up to 0.09 kT at
    4,000 samples per window.
  - **Profiles:** both MBAR and WHAM recover the exact binned F within
    statistical error.
  - **Exact identity:** a single window reproduces direct exponential
    reweighting to 1e-12.
  - **pymbar:** MBAR agrees with pymbar 4.0.3 to 1e-6, when pymbar is
    installed.
- **Alanine dipeptide in water**
  ([validation](validation.md#umbrella-sampling-cross-check)):
  - **Pull:** a `MovingRestraint` dragged φ once around the circle to seed 36
    windows (work −0.6 kJ/mol for the closed loop).
  - **Agreement with the adaptive methods:** umbrella-sampling MBAR gives
    ΔF = 8.11 ± 0.25 kJ/mol against 8.56–8.68 for OPES (PLUMM, PLUMED) and
    WT-MetaD, with F(φ) within 0.33–0.51 kJ/mol RMS.
  - **WHAM:** on 1° bins it agrees with MBAR within 0.015 kJ/mol.
