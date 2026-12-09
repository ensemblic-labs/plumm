# PLUMED's RMSD

`plumm.RMSD` is PLUMED's `RMSD` collective variable as an OpenMM force. Unlike
OpenMM's `RMSDForce` (and `cvpack.RMSD`), which superimposes and measures the
same unweighted group of atoms, it takes two sets of weights:

- **alignment weights** (PLUMED's PDB occupancy column) define the centre and,
  with `type="optimal"`, the rotation that superimposes the reference;
- **displacement weights** (the beta column) define which atoms the deviation
  is measured over.

So it can align on a protein and measure how far a ligand moved, or align on a
domain and measure a loop.

```python
from plumm import RMSD, Variable, OPES

rmsd = RMSD(reference_nm, atoms, align=align_weights, displace=displace_weights,
            type="optimal", squared=False, pbc=True, name="rmsd")
rmsd = RMSD.from_pdb("reference.pdb", type="optimal")  # PLUMED's REFERENCE file
bias = OPES(system, [Variable(rmsd, 0.02, 0.0, 1.0)], barrier=30)
```

## Definition

With alignment weights a and displacement weights w, each normalized to sum to
one (uniform if they sum to zero, as PLUMED):

    d = sqrt( Σ_i w_i | x_i − c(x) − M (x'_i − c(x')) |² ),   c(x) = Σ_i a_i x_i

- `type="optimal"` (`TYPE=OPTIMAL`): M is the rotation that best superimposes
  the reference x' with the weights a (Kearsley's quaternion method).
- `type="simple"` (`TYPE=SIMPLE`): M is the identity; only the centres are
  aligned. This is PLUMED's default, which does not remove rotation, so `type`
  has no default here.
- `squared=True` (`SQUARED`): the mean square displacement, in nm².
- `pbc=True` (PLUMED's default, unless `NOPBC`): the atoms are first made
  whole in the order given, each placed at the minimum image of the previous
  one. It needs a periodic System; pass `pbc=False` otherwise.

When the two sets of weights differ, the rotation is no longer optimal for the
displacement, and the forces include the derivative of the rotation (first-order
perturbation of the quaternion eigenvector), as PLUMED's. When they are equal,
the value equals `cvpack.RMSD`'s.

`RMSD.from_pdb` reads PLUMED's format: serial numbers from 1 (hybrid-36 above
99,999) give the atom indices, coordinates are in Å, and reading stops at `END`
or `ENDMDL`. The occupancy and beta columns are required.

## Implementation

With the native backend built (see [native backend](native.md)), the CV is
evaluated by the compiled `CVBiasForce` on the platform: inside every PLUMM
bias (host and device backends), and in a System through `addToSystem`. Its
GPU kernel runs one work group per CV: the molecule rebuild as a parallel scan
of lattice shifts, batched double-precision reductions, and one thread for the
4×4 eigenproblem and, with differing weights, the rotation derivative (a 4×4
linear solve). Without the native backend, the same calculation runs in Python
through OpenMM's `PythonForce`, on any platform, at about half the speed of
`cvpack.RMSD` on a GPU.

## Validation

`tests/test_rmsd.py`, for both implementations and on Reference and CUDA:

- against `plumed driver` (PLUMED 2.10.1, `PLUMM_TEST_PLUMED=1`): values and
  forces (`--dump-forces`) for `OPTIMAL` and `SIMPLE`, with and without
  `SQUARED`, with uniform and with separate weights including zero weights, half
  the frames split across the box. Values agree to 2e-11 and forces to 2e-9.
- forces against finite differences of the value, to 1e-8, for every type and
  for separate weights;
- uniform weights against `cvpack.RMSD` (values and forces);
- split molecules against whole ones;
- a Metadynamics bias on it, on the host and device backends, against the
  value at the hill centres.

## Throughput

OPES (pace 500) on alanine heavy-atom RMSD in water, GTX 1650 Ti, mixed
precision, median of three 4,000-step runs; unbiased about 1,570 ns/day:

| CV | Host backend | Device backend |
| --- | ---: | ---: |
| `cvpack.RMSD` | 1,397 | 1,635 |
| `plumm.RMSD` | 1,310 | 1,605 |
| `plumm.RMSD`, `pbc=False` | 1,353 | 1,619 |
| `plumm.RMSD`, separate weights | | 1,474 |
| `plumm.RMSD` in Python (no native backend) | about 660 | |

The device kernel takes 23 µs per evaluation (38 µs with separate weights).
`cvpack.RMSD` on the device backend uses the same eigen-solver.
