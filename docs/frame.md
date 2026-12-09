# CVs in a fitted frame (PLUMED's FIT_TO_TEMPLATE)

PLUMED's `FIT_TO_TEMPLATE TYPE=OPTIMAL` superimposes a template (usually a
protein's backbone) on a reference every step, and the CVs that follow see
every position in that frame. Funnel metadynamics and the OneOPES
trypsin–benzamidine inputs use it to measure a ligand's position relative to
points fixed in the protein's frame (`FIXEDATOM`). PLUMM's equivalents:

```python
from plumm import Center, FittedFrame, FrameCoordination, FrameDistance, RationalSwitch

frame = FittedFrame.from_pdb("fit_tem.pdb")     # FIT_TO_TEMPLATE REFERENCE=fit_tem.pdb TYPE=OPTIMAL
ligand = Center([3232, 3235, 3236, 3239, 3240, 3242, 3244, 3246, 3248])
v1 = (4.070, 3.450, 3.834)                       # v1: FIXEDATOM AT=4.070,3.450,3.834

z = FrameDistance(frame, v1, ligand, "z", name="d1.z")             # d1: DISTANCE ATOMS=v1,lig COMPONENTS
radius = FrameDistance(frame, v1, ligand, "sqrt(x*x+y*y)", name="radius")
funnel = FrameDistance(frame, v1, ligand,
                       "(sqrt(x*x+y*y)+0.5*(-1.6+z))*step(-z+1.2)+(sqrt(x*x+y*y)-0.2)*step(z-1.2)")
nv9 = FrameCoordination(frame, (3.266, 4.103, 3.648), water_oxygens,  # COORDINATION GROUPA=v9 GROUPB=WO
                        switch=RationalSwitch(0.25, nn=2, mm=6, d_max=0.6), name="NV9")
```

## Definitions

- **`FittedFrame(reference, atoms, weights=None, *, pbc=True)`**, or
  `FittedFrame.from_pdb(path)` (FIT_TO_TEMPLATE's REFERENCE file: serials
  from 1, Å, alignment weights in the occupancy column). A position x is seen
  as x' = Rᵀ(x − c) + c_ref, where c and c_ref are the template's and the
  reference's centres with the normalized alignment weights and R is the
  rotation that best superimposes the reference on the template (Kearsley's
  quaternion method, PLUMED's RMSD). With `pbc` the template is first made
  whole in its order.
- **`FrameDistance(frame, origin, point, expression, *, pbc=True)`**: a
  function of the components x, y, z of `point` − `origin` in the fitted
  frame: `DISTANCE ATOMS=o,point COMPONENTS` with `o: FIXEDATOM AT=origin`,
  then a `MATHEVAL` (Lepton syntax, `step` included). `point` is an atom or a
  `Center` (made whole in order); the distance is the minimum image.
- **`FrameCoordination(frame, origin, group, *, switch, pbc=True)`**:
  `COORDINATION GROUPA=o GROUPB=group` for a point fixed in the frame, with a
  `RationalSwitch` evaluated from r² as COORDINATION does.

Forces include the alignment's derivatives: through the centre c and through
the rotation (first-order perturbation of the quaternion eigenvector, as
PLUMED's RMSD). PLUMED reaches the same forces another way (FIT_TO_TEMPLATE's
`apply` rebuilds the rotation's derivative from the downstream virial); its
forces are the gradient of its values (checked by finite differences through
its driver), so PLUMM computes that gradient directly.

The fixed point is mapped into the lab frame (o = R(origin − c_ref) + c)
rather than every atom into the fitted frame; distances are rotation
invariant, so only rounding differs (1e-12).

## Evaluation

Native (`CVBiasForce` CV type 9) on the Reference and CUDA platforms, Python
(`PythonForce`) otherwise. On the device one work group per CV aligns the
template (the minimum images of the steps between atoms, scanned; centre and
correlation matrix by block reductions; PLUMED's rotation by the RMSD code's
eigen-solver) and evaluates a `FrameDistance` with all its forces (the
expression compiled by OpenMM's expression generator). A `FrameCoordination`'s
pairs run over all blocks; the force on its origin is reduced per block and
passed through the alignment to the template atoms by one work group.

The forces of one Context share the alignments: a force evaluated later in
the same force evaluation (OpenMM's `computeForceCount`) reuses the
superposition of a template (the same atoms, reference, weights and
periodicity) that an earlier force computed, and does only its own CV and
forces. In a stack of walls and OPES biases on CVs of one `FIT_TO_TEMPLATE`
(the trypsin–benzamidine OneOPES inputs) the template is aligned once a step.
Several walls go into one force with `combine_walls` (see
[restraints](restraints.md)).

On the trypsin–benzamidine system (47369 atoms, GTX 1650 Ti, mixed
precision, 58.1 ns/day unbiased), each CV as a force costs 1–2%: `d1.z`
57.6, `NV9` (14704 waters) 57.1 ns/day. Their atoms stay free for OpenMM's
atom reordering (minimum images throughout).

## Walls and constant pressure

Walls and restraints take any of these CVs; with `backend="device"` they are
evaluated on the platform (see [restraints](restraints.md)):

```python
UpperWall(system, Variable(funnel, None, -5, 5, 11), 0, 10000, backend="device")   # UPPER_WALLS ARG=funnel
UpperWall(system, Variable(z, None, -5, 5, 11), 2.5, 4000, backend="device")
LowerWall(system, Variable(z, None, -5, 5, 11), 0.2, 5000, backend="device")
```

At constant pressure (OpenMM's `MonteCarloBarostat`), the native CVs read the
box at every evaluation, OPES deposits on the device while the box changes,
`OPESExpanded`'s inner Context follows the box, and replica exchange swaps
boxes with configurations (`tests/test_npt.py`). The barostat's acceptance
uses the biased energy. The native force processes a step once, at its first
evaluation: when the barostat acts, that is its energy at the step's starting
positions.

## Validation

`tests/test_frame.py`:

- against PLUMED 2.10.1's driver (`PLUMM_TEST_PLUMED=1`, `--dump-forces`):
  `d1.z`, `radius`, the funnel, a linear combination of the components with
  an atom as the point, and coordinations with and without `D_MAX`, in cubic
  and triclinic boxes, including a template split across the box. Values
  agree to 1e-11, forces to 1e-9 (CUDA: 1e-8);
- native (Reference, CUDA) against Python, forces against finite
  differences, invariance to lattice shifts, CUDA atom reordering,
  serialization and a bias on either backend.
