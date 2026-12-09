# PLUMED's switching-function CVs

`plumm.Coordination` and `plumm.ContactMap` are PLUMED's `COORDINATION` and
`CONTACTMAP` with `RATIONAL` switching functions, as OpenMM forces that any
PLUMM bias accepts. They cover the CVs of the OneOPES chignolin inputs (an HLDA
combination of contacts, the coordination of the Cα centre with water, an
end-to-end contact) and the water coordinations of its trypsin inputs.

```python
from plumm import Center, ContactMap, Coordination, RationalSwitch

# bubble: COORDINATION GROUPA=centerca GROUPB=WO SWITCH={RATIONAL D_0=0.0 R_0=0.4 NN=2 MM=6}
bubble = Coordination([Center(ca)], water_oxygens, switch=RationalSwitch(0.4, nn=2, mm=6), name="bubble")

# cNC: COORDINATION GROUPA=1 GROUPB=164 SWITCH={RATIONAL D_0=0.0 R_0=0.3 NN=6 MM=8}
cnc = Coordination([0], [163], switch=RationalSwitch(0.3, nn=6, mm=8), name="cNC")

# hlda: COMBINE of six one-contact CONTACTMAPs with COEFFICIENTS
hlda = ContactMap([(22, 145), (119, 45), (55, 100), (55, 107), (86, 100), (71, 86)],
                  [RationalSwitch(0.3, nn=6, mm=8)]*4
                  + [RationalSwitch(0.15, d_0=0.08, nn=6, mm=8), RationalSwitch(0.12, d_0=0.17, nn=6, mm=8)],
                  weights=[0.6188, 0.5975, 0.5045, -0.0708, 0.0217, 0.0140], name="hlda")
```

Atom indices are OpenMM's (from 0; PLUMED's from 1). Lengths are nm.

## Switching function

`RationalSwitch(r_0, d_0=0, nn=6, mm=0, d_max=None)` is
`SWITCH={RATIONAL R_0 D_0 NN MM D_MAX}`:

    s(r) = (1 − x^nn) / (1 − x^mm),   x = (r − d_0)/r_0,   s = 1 for r ≤ d_0

with `mm=0` meaning `2*nn`. With `d_max`, s is 0 beyond it and, as PLUMED
does by default, stretched and shifted to run from 1 at r = 0 to 0 at `d_max`.
It is evaluated as PLUMED 2.10 does: the second-order expansion PLUMED uses
within 5·10¹⁰ ε of x = 1, the simplified form 1/(1 + x^nn) when mm = 2 nn,
and, for COORDINATION, the evaluation from r² (in x² when nn and mm are even
and d_0 = 0). The function must decay (nn < mm).

## The CVs

- **`Coordination(group_a, group_b=None, *, switch, pair=False, pbc=True)`**:
  Σ s(r) over PLUMED's pairs: every pair of points of `group_a` (GROUPA only),
  every point of `group_a` with every point of `group_b` (GROUPB), or the two
  groups in order (`pair=True`, PAIR). A pair of the same point is skipped.
- **`ContactMap(pairs, switches, *, weights=None, references=None, cmdist=False, pbc=True)`**:
  Σ w_k (s_k(r_k) − c_k) (`SUM`), or Σ [w_k (s_k(r_k) − c_k)]² with
  `cmdist=True` (`CMDIST`); one switching function for all contacts or one
  each (`SWITCHn`), weights `WEIGHTn` (default 1), references `REFERENCEn`
  (default 0). A `COMBINE` of one-contact maps with `COEFFICIENTS` (powers 1,
  parameters 0) is a ContactMap with those weights.
- **Points** are atom indices or `Center(atoms, weights=None)`, PLUMED's
  `CENTER` virtual atom: weights normalized to sum to one (equal by default,
  the geometric centre; pass masses for `COM`). With `pbc`, the members are
  made whole in their order first, as CENTER does unless `NOPBC`.
- **Periodic boundaries**: distances are minimum images, as PLUMED's
  `Pbc::distance` (OpenMM's lattice reduction, then, in a triclinic box, the
  shortest of the 27 neighbouring images). `pbc=False` is `NOPBC` and needs no
  periodic System.
- **Neighbour lists**: PLUMED's `NLIST` drops pairs beyond `NL_CUTOFF` at its
  last update, an approximation of the full sum these CVs compute; with
  `D_MAX` well below `NL_CUTOFF` (as in the OneOPES inputs) the two agree.
- `GYRATION TYPE=RADIUS` (not mass weighted) is CVPack's `RadiusOfGyration`
  for a molecule that is whole, as OpenMM keeps them.

## Evaluation

With the native backend built, the CVs are evaluated on the platform by
`CVBiasForce` (CV type 8, a switching sum): one thread per pair, the centres
first (one work group each: the minimum-image steps between members in
parallel, then a prefix sum), forces as 64-bit fixed point as OpenMM's, and
the force on a centre shared by every pair reduced per work group. Without it,
in Python (OpenMM's `PythonForce`), from the positions of the CV's atoms.

Speed (solvated alanine, 230 waters, GTX 1650 Ti, mixed precision; OPES
Explore on the device backend), ns/day:

| CV | ns/day |
| --- | ---: |
| unbiased | 1921 |
| φ (CVPack torsion) | 1806 |
| 3-contact `ContactMap` | 1784 |
| `Coordination` of a 10-atom centre with 230 water O | 1600 |

On this GPU the cost is latency of double precision, not the number of pairs:
the torsion kernel alone takes 9 µs per step, the coordination's kernels
about 21 µs.

The atoms of a periodic switching sum stay free for OpenMM's atom reordering
(the CV uses only minimum images, and centres are rebuilt from the steps
between members; the reorder listener follows the atoms). Marking the
waters as distinct, as other CVs' atoms are, would freeze the solvent's order
and slow OpenMM's nonbonded kernels: with the 1907 waters of chignolin's
`bubble` CV, a replica runs at 207 ns/day instead of 325.

## Validation

`tests/test_switching.py`:

- against PLUMED 2.10.1's driver (`PLUMM_TEST_PLUMED=1`, `--dump-forces`):
  COORDINATION (GROUPA only, GROUPB, PAIR, D_0, D_MAX, a CENTER), CONTACTMAP
  (SUM with weights and references, CMDIST, a CENTER) and the chignolin HLDA
  COMBINE, in cubic and triclinic boxes, including contacts at and next to
  x = 1 and inside D_0. Values agree to 1e-12 and forces to 1e-11 (CUDA: 1e-8);
- the native evaluation (Reference and CUDA) against the Python one, forces
  against finite differences, invariance to lattice shifts of any atom
  (including a centre's), serialization, and a bias driven by each backend;
- GYRATION TYPE=RADIUS against CVPack's `RadiusOfGyration`.
