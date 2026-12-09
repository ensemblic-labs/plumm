"""PLUMED's RMSD CV: separate alignment and displacement weights, OPTIMAL or SIMPLE."""

import math
from pathlib import Path

import cvpack
import numpy as np
import openmm as mm
from openmm import unit

from ._standin import NativeStandIn

_EPSILON = np.finfo(float).eps  # PLUMED's epsilon: weights summing below it become uniform.

# m = sum_ab rr01[a, b]*_DM[:, :, a, b], PLUMED's 4x4 quaternion matrix (minimized: lowest eigenvalue).
_DM = np.zeros((4, 4, 3, 3))
for (i, j), entries in {
    (0, 0): {(0, 0): -2, (1, 1): -2, (2, 2): -2}, (1, 1): {(0, 0): -2, (1, 1): 2, (2, 2): 2},
    (2, 2): {(0, 0): 2, (1, 1): -2, (2, 2): 2}, (3, 3): {(0, 0): 2, (1, 1): 2, (2, 2): -2},
    (0, 1): {(1, 2): -2, (2, 1): 2}, (0, 2): {(0, 2): 2, (2, 0): -2}, (0, 3): {(0, 1): -2, (1, 0): 2},
    (1, 2): {(0, 1): -2, (1, 0): -2}, (1, 3): {(0, 2): -2, (2, 0): -2}, (2, 3): {(1, 2): -2, (2, 1): -2},
}.items():
    for (a, b), value in entries.items():
        _DM[i, j, a, b] = _DM[j, i, a, b] = value

# rotation[a, b] = q @ _DR[a, b] @ q, PLUMED's rotation bringing the reference onto the positions.
_DR = np.zeros((3, 3, 4, 4))
for (a, b), terms in {
    (0, 0): {(0, 0): 1, (1, 1): 1, (2, 2): -1, (3, 3): -1}, (1, 1): {(0, 0): 1, (1, 1): -1, (2, 2): 1, (3, 3): -1},
    (2, 2): {(0, 0): 1, (1, 1): -1, (2, 2): -1, (3, 3): 1},
    (0, 1): {(0, 3): 2, (1, 2): 2}, (0, 2): {(0, 2): -2, (1, 3): 2}, (1, 2): {(0, 1): 2, (2, 3): 2},
    (1, 0): {(0, 3): -2, (1, 2): 2}, (2, 0): {(0, 2): 2, (1, 3): 2}, (2, 1): {(0, 1): -2, (2, 3): 2},
}.items():
    for (i, j), value in terms.items():
        _DR[a, b, i, j] += value/2
        _DR[a, b, j, i] += value/2


def _normalized(weights, n):
    """PLUMED's RMSD::setAlign/setDisplace: weights over their sum, uniform if the sum is below epsilon."""
    weights = np.asarray(weights, dtype=float)
    total = weights.sum()
    return weights/total if total > _EPSILON else np.full(n, 1.0/n)


def _minimum_image(delta, box):
    """OpenMM's minimum image for its reduced (lower-triangular) box vectors, rounding halves up as the native
    plummPlumedRMSDValue does (Python's round() rounds them to even)."""
    delta = delta-box[2]*math.floor(delta[2]/box[2][2]+0.5)
    delta = delta-box[1]*math.floor(delta[1]/box[1][1]+0.5)
    return delta-box[0]*math.floor(delta[0]/box[0][0]+0.5)


class _PlumedRMSDKernel:
    """Value and derivatives of PLUMED's RMSD (tools/RMSD.cpp) for the listed atoms, in their order.

    A picklable callable: PythonForce saves it with XmlSerializer.
    """

    def __init__(self, reference, align, displace, optimal, squared, pbc):
        n = len(reference)
        self.align = _normalized(align, n)
        self.displace = _normalized(displace, n)
        # The reference centred with the alignment weights (setAlign with remove_center).
        reference = np.asarray(reference, dtype=float)
        self.reference = reference-self.align @ reference
        self.optimal, self.squared, self.pbc = bool(optimal), bool(squared), bool(pbc)
        # PLUMED compares the normalized vectors exactly.
        self.equal = np.array_equal(self.align, self.displace)

    def evaluate(self, positions, box=None):
        """(value, derivatives) at positions (n, 3), nm; with pbc, the atoms are first made whole in order."""
        x = np.array(positions, dtype=float)
        if self.pbc:
            if box is None:
                raise ValueError("pbc=True needs periodic box vectors")
            for i in range(1, len(x)):
                x[i] = x[i-1]+_minimum_image(x[i]-x[i-1], box)
        if self.optimal:
            value, derivatives = self._optimal(x)
        else:
            value, derivatives = self._simple(x)
        if not self.squared:
            value = math.sqrt(value)
            derivatives = derivatives*(0.5/value) if value > 0 else derivatives*0
        return value, derivatives

    def _simple(self, x):
        a, w, ref = self.align, self.displace, self.reference
        apos, aref, dpos, dref = a @ x, a @ ref, w @ x, w @ ref
        shift = (apos-aref)-(dpos-dref)
        displacement = (x-apos)-(ref-aref)
        return float(w @ np.einsum("ij,ij->i", displacement, displacement)), \
            2*(w[:, None]*displacement+a[:, None]*shift)

    def _optimal(self, x):
        a, w, ref = self.align, self.displace, self.reference
        center = a @ x
        rr01 = np.einsum("i,ia,ib->ab", a, x-center, ref)
        values, vectors = np.linalg.eigh(np.einsum("ab,ijab->ij", rr01, _DM))
        q = vectors[:, 0]
        rotation = np.einsum("i,abij,j->ab", q, _DR, q)
        d = x-center-ref @ rotation.T
        if self.equal:
            # The roto-translation is optimal for the displacement too: no rotation derivatives.
            return float(a @ np.einsum("ij,ij->i", d, d)), 2*a[:, None]*d
        # Rotation derivatives from first-order perturbation of the lowest eigenvector.
        dq_dm = np.einsum("jl,il,l,k->ijk", vectors[:, 1:], vectors[:, 1:], 1/(values[0]-values[1:]), q)
        dq_drr01 = np.einsum("ijk,jkab->iab", dq_dm, _DM)
        ddist_drotation = -2*np.einsum("i,ia,ib->ab", w, d, ref)
        # d rotation[a, b]/d q = 2 _DR[a, b] q.
        ddist_dq = 2*np.einsum("ab,abij,j->i", ddist_drotation, _DR, q)
        ddist_drr01 = np.einsum("i,iab->ab", ddist_dq, dq_drr01)
        ddist_dcenter = -2*(w @ d)
        derivatives = 2*w[:, None]*d+a[:, None]*(ref @ ddist_drr01.T+ddist_dcenter)
        return float(w @ np.einsum("ij,ij->i", d, d)), derivatives

    def __call__(self, state):
        positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer) if self.pbc else None
        value, derivatives = self.evaluate(positions, box)
        return value, -derivatives


class RMSD(NativeStandIn, cvpack.CollectiveVariable, mm.PythonForce):
    r"""PLUMED's ``RMSD``: align on one set of weights, measure displacement with another.

    With alignment weights :math:`a_i` and displacement weights :math:`w_i`,
    each normalized to sum to one (uniform if they sum to zero, as PLUMED),

    .. math::

        d = \sqrt{\sum_i w_i \left\| x_i - c(x) - M (x'_i - c(x')) \right\|^2},
        \qquad c(x) = \sum_i a_i x_i

    where :math:`x'` is the reference. ``type="optimal"`` (PLUMED's
    ``TYPE=OPTIMAL``) takes :math:`M` as the rotation that best superimposes
    the reference with weights :math:`a` (Kearsley's quaternion method);
    ``type="simple"`` (``TYPE=SIMPLE``, PLUMED's default) uses no rotation,
    only the centres. An atom with :math:`a_i = 0` does not take part in the
    alignment, one with :math:`w_i = 0` not in the displacement. When the two
    sets of weights differ, the forces include the rotation's own derivative,
    as PLUMED's.

    Parameters
    ----------
    referencePositions
        Reference coordinates (nm, or a Quantity): one row per atom of
        ``atoms``, in that order, or a whole-system array indexed by atom.
    atoms
        Atom indices. Their order matters with ``pbc``: as PLUMED, each atom
        is placed at the minimum image of the previous one.
    align, displace
        Alignment and displacement weights, one per atom (PLUMED's PDB
        occupancy and beta columns). Default 1 for every atom.
    type
        "optimal" or "simple". Required: PLUMED defaults to SIMPLE, which
        does not remove rotation, so the choice is made explicit here.
    squared
        The mean-square displacement instead of its root (``SQUARED``).
    pbc
        Make the atoms whole before the calculation, as PLUMED does unless
        ``NOPBC``. Needs a periodic System; use False otherwise.
    name
        The CV's name.

    With PLUMM's native backend built, the CV is evaluated by its compiled
    force on the platform (in a System, with ``addToSystem``, and inside every
    PLUMM bias); otherwise in Python (OpenMM's PythonForce), from the positions
    of ``atoms`` only.
    """

    def __init__(self, referencePositions, atoms, align=None, displace=None, *, type, squared=False, pbc=True,
                 name="rmsd"):
        atoms = [int(i) for i in atoms]
        n = len(atoms)
        if n == 0:
            raise ValueError("RMSD needs at least one atom")
        if len(set(atoms)) != n or min(atoms) < 0:
            raise ValueError("atoms must be distinct nonnegative indices")
        if type not in ("optimal", "simple"):
            raise ValueError('type must be "optimal" or "simple"')
        reference = referencePositions
        if unit.is_quantity(reference):
            reference = reference.value_in_unit(unit.nanometer)
        reference = np.array([[float(c) for c in row] for row in reference])
        if reference.ndim != 2 or reference.shape[1] != 3:
            raise ValueError("referencePositions must have three coordinates per row")
        if len(reference) != n:
            if len(reference) <= max(atoms):
                raise ValueError("referencePositions needs one row per atom, or one per system particle")
            reference = reference[atoms]
        if not np.all(np.isfinite(reference)):
            raise ValueError("Reference positions must be finite")
        weights = []
        for label, values in (("align", align), ("displace", displace)):
            values = np.ones(n) if values is None else np.asarray(values, dtype=float)
            if values.shape != (n,) or not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError(f"{label} needs one finite nonnegative weight per atom")
            weights.append(values)
        kernel = _PlumedRMSDKernel(reference, weights[0], weights[1], type == "optimal", squared, pbc)
        super().__init__(kernel)
        self.setParticles(atoms)
        self.setUsesPeriodicBoundaryConditions(bool(pbc))
        self._registerCV(name, unit.nanometer**2 if squared else unit.nanometer,
                         referencePositions=reference.tolist(), atoms=atoms,
                         align=weights[0].tolist(), displace=weights[1].tolist(),
                         type=type, squared=bool(squared), pbc=bool(pbc))

    def _native_spec(self):
        """The CV for plumm.native (CVBiasForce's PLUMED RMSD)."""
        from . import native
        args = self._args
        return dict(kind=native.PLUMED_RMSD, atoms=args["atoms"], pbc=args["pbc"], reference=args["referencePositions"],
                    align=args["align"], displace=args["displace"], optimal=args["type"] == "optimal",
                    squared=args["squared"])

    def _identity_range(self):
        return (0.0, 1e4 if self._args["squared"] else 1e2)

    @classmethod
    def from_pdb(cls, path, *, type, squared=False, pbc=True, name="rmsd"):
        """From a PLUMED REFERENCE file: atom serial numbers (from 1, hybrid-36 above 99999),
        coordinates in Å, alignment weights in the occupancy column and displacement weights in the
        beta column. Reading stops at END or ENDMDL, as PLUMED."""
        atoms, reference, align, displace = [], [], [], []
        for line in Path(path).read_text().splitlines():
            line = line.ljust(80)
            record = line[:6].strip()
            if record in ("END", "ENDMDL"):
                break
            if record not in ("ATOM", "HETATM"):
                continue
            try:
                atoms.append(_hybrid36(line[6:11])-1)
                reference.append([float(line[30+8*k:38+8*k])/10 for k in range(3)])
                align.append(float(line[54:60]))
                displace.append(float(line[60:66]))
            except ValueError:
                raise ValueError(f"Malformed PDB atom record (serial, coordinates, occupancy and beta are "
                                 f"required): {line.rstrip()}") from None
        return cls(np.array(reference), atoms, align, displace, type=type, squared=squared, pbc=pbc, name=name)


def _hybrid36(field):
    """Decode a 5-character PDB serial number (decimal, or hybrid-36 above 99999)."""
    text = field.strip()
    if not text:
        raise ValueError("empty serial number")
    if text.lstrip("-").isdigit():
        return int(text)
    text = text.rjust(5)
    # A0000 follows 99999; a0000 follows ZZZZZ.
    if text[0].isupper() and text.isalnum():
        return int(text, 36)-10*36**4+10**5
    if text[0].islower() and text.isalnum():
        return int(text.upper(), 36)+16*36**4+10**5
    raise ValueError(f"invalid serial number {field!r}")


RMSD.registerTag("!plumm.RMSD")
