# Trajectory reweighting

`TrajectoryReweighting` calculates weighted observables and histogram free
energies from aligned trajectory samples. It uses the total applied bias:

```text
log_weight(t) = V_total(t) / kT
mean(A) = sum_t exp(log_weight(t)) A(t) / sum_t exp(log_weight(t))
```

This follows [PLUMED REWEIGHT_BIAS](https://www.plumed.org/doc-v2.10/user-doc/html/_r_e_w_e_i_g_h_t__b_i_a_s.html).
Do not subtract OPES `rct`. Include every additional bias whose effect you
intend to remove. The formula assumes a static or sufficiently slowly changing
bias and adequate sampling; it does not correct arbitrary nonequilibrium
transients. Select equilibrated data, or equilibrate and collect data after
freezing the learned bias. Block error bars alone cannot establish convergence.

## Reading COLVAR

```python
import numpy as np
from plumm import TrajectoryReweighting

trajectory = TrajectoryReweighting.from_colvar(
    "outputs/adaptive/COLVAR", cvs=["r"], temperature=300,
    start=21, stop=None, stride=1,
)
mean = trajectory.mean(trajectory.values[:, 0], blocks=5)
print(mean.value, mean.standard_error, mean.effective_sample_size)

fes = trajectory.fes([np.linspace(0.01, 1.5, 101)], blocks=5)
fes.write("outputs/reweighted-FES")
```

`start`, `stop` and `stride` select rows using Python slicing conventions.
Choose them for your trajectory; these example values are not an equilibration
prescription. The temperature must match the sampled ensemble. Input energies
are kJ/mol. Values and bin edges use the CV's MD units.

The loader automatically selects a single `*.total_bias` column when present,
otherwise a single `*.bias` column. An ambiguous file requires explicit
`bias_columns`. For a file with separately logged OPES and restraint energies:

```python
trajectory = TrajectoryReweighting.from_colvar(
    "COLVAR", ["phi", "psi"], temperature=300,
    bias_columns=["opes.bias", "restraint.bias"],
)
```

The selected energies are summed. Do not select both a total and its component
energies. Periodic bounds are inferred from COLVAR metadata and samples are
wrapped into the corresponding half-open intervals. Selected raw table
columns are also available through `trajectory.columns`.

For other trajectory formats, construct directly:

```python
trajectory = TrajectoryReweighting(
    cv_samples, total_bias_in_kj_per_mol / kT_in_kj_per_mol,
    temperature=300, names=["phi", "r"], periodic=[(-np.pi, np.pi), None],
)
```

Samples have shape `(frames, CVs)`; a one-dimensional vector is accepted for
one CV. The second argument is dimensionless log weights, not energies.
Weighted means accept scalar or vector observables with the same leading frame
axis. For angular observables, use sine/cosine averages when a circular mean is
needed; the ordinary arithmetic mean does not account for the seam.

## Histograms and uncertainty

`fes(edges)` accepts one explicit, strictly increasing bin-edge array per CV.
All selected samples must lie in the domain. Periodic edges must cover the
full period. Nonuniform bins are supported. Histogram mass is normalised and
divided by bin volume before taking `-kT log(density)`. The minimum of the full
FES is shifted to zero. This is a histogram estimator, not a smoothed KDE.
Array axes follow CV order, as in NumPy `histogramdd`; this differs from
OpenMM's reversed grid-axis convention.
Histograms are limited to eight million bins to bound memory use.

Weights and per-bin sums are calculated in log space. This preserves finite
free energies even when a tiny probability underflows in the returned density
array. Truly unobserved bins have zero density and `+inf` free energy; no
pseudocount is inserted.

Set `blocks` to at least two for contiguous delete-one-block jackknife errors.
Blocks must be equal in size, contain at least two frames each, and together
cover the selected data. Therefore the selected frame count must be divisible
by `blocks`. Use blocks longer than the relevant correlation time and examine
sensitivity to block length. The default `blocks=0` returns no errors.

For FES errors, each jackknife estimate uses the **same reference bin**: the
minimum-FES bin of the full estimate. A bin absent in any replicate has `nan`
error. If the reference bin disappears in any replicate, all relative FES
errors are `nan`. An error of zero at the reference bin is a consequence of the
chosen gauge, not evidence of zero sampling uncertainty.

`effective_sample_size` is `(sum w)^2/sum(w^2)`. It measures concentration of
weights; it is not corrected for trajectory autocorrelation.

`ReweightedFES.write(path)` exports bin centers, `file.free`, and optionally
`file.free_error` in a PLUMED-style table, with CV0 varying fastest. Metadata
marks `grid_kind=histogram_bin_centers`. This is an analysis output and is not
an OpenMM spline table or a restart file.

## CLI

```bash
plumm reweight --colvar COLVAR --cvs r \
  --bias-columns opes.bias restraint.bias --temperature 300 \
  --grid-min 0.01 --grid-max 1.5 --bins 100 \
  --discard 1001 --stride 1 --blocks 10 --output outputs/reweighted
```

`--discard` counts initial rows. `--bins` can supply one shared count or one
count per CV. The output directory must be empty; it receives `FES` and a JSON
summary containing means, optional mean errors, frame count and effective
sample size. Sparse FES bins may have `inf` energies or `nan` errors as above.
