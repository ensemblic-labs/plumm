"""CVs in the frame of PLUMED's FIT_TO_TEMPLATE TYPE=OPTIMAL: positions relative to fixed points of a fitted
template (DISTANCE COMPONENTS with FIXEDATOM, then MATHEVAL), and the coordination of such a point."""

import math
from pathlib import Path

import cvpack
import numpy as np
import openmm as mm
from openmm import unit

from ._standin import NativeStandIn
from .rmsd import _DM, _DR, _hybrid36
from .switching import Center, RationalSwitch, _minimum_image, _switch

_EPSILON = np.finfo(float).eps


class FittedFrame:
    r"""PLUMED's ``FIT_TO_TEMPLATE TYPE=OPTIMAL``: the frame in which a template is superimposed on its reference.

    Every position :math:`x` is seen as :math:`x' = R^T (x - c) + c_{ref}`, where :math:`c` and
    :math:`c_{ref}` are the template's and the reference's centres with the alignment weights (normalized),
    and :math:`R` the rotation that best superimposes the reference on the template (Kearsley's quaternion
    method, as PLUMED's RMSD). With ``pbc`` the template atoms are made whole in their order first.

    PLUMED's forces through the alignment (FIT_TO_TEMPLATE's apply, including the rotation's derivative)
    are the gradient of the fitted-frame CVs; PLUMM computes that gradient directly.

    Parameters
    ----------
    reference
        Reference positions (nm), one row per atom of ``atoms``.
    atoms
        The template's atom indices, in order.
    weights
        Alignment weights (PLUMED's occupancy column), default 1. They must not sum to zero.
    """

    def __init__(self, reference, atoms, weights=None, *, pbc=True):
        atoms = [int(i) for i in atoms]
        if not atoms or len(set(atoms)) != len(atoms) or min(atoms) < 0:
            raise ValueError("a FittedFrame needs distinct nonnegative atom indices")
        if unit.is_quantity(reference):
            reference = reference.value_in_unit(unit.nanometer)
        reference = np.array([[float(c) for c in row] for row in reference])
        if reference.shape != (len(atoms), 3) or not np.all(np.isfinite(reference)):
            raise ValueError("reference needs three finite coordinates per atom")
        weights = np.ones(len(atoms)) if weights is None else np.asarray(weights, dtype=float)
        if weights.shape != (len(atoms),) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("weights needs one finite nonnegative weight per atom")
        if weights.sum() == 0:
            raise ValueError("the alignment weights sum to zero (PLUMED: check the occupancy column)")
        self.atoms, self.reference, self.weights, self.pbc = atoms, reference, weights, bool(pbc)

    @classmethod
    def from_pdb(cls, path, *, pbc=True):
        """From FIT_TO_TEMPLATE's REFERENCE file: serials from 1, Å, alignment weights in the occupancy column."""
        atoms, reference, weights = [], [], []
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
                weights.append(float(line[54:60]))
            except ValueError:
                raise ValueError(f"Malformed PDB atom record (serial, coordinates and occupancy are required): "
                                 f"{line.rstrip()}") from None
        return cls(np.array(reference), atoms, weights, pbc=pbc)

    def as_dict(self):
        return dict(reference=self.reference.tolist(), atoms=self.atoms, weights=self.weights.tolist(), pbc=self.pbc)

    def _spec(self):
        """For the native force: the template (first among the CV's particles), its reference and weights."""
        return dict(frame_atoms=len(self.atoms), frame_reference=self.reference.tolist(),
                    frame_weights=self.weights.tolist(), frame_pbc=self.pbc)


def _frame(value):
    if isinstance(value, FittedFrame):
        return value
    if isinstance(value, dict):
        return FittedFrame(**value)
    raise TypeError("frame must be a FittedFrame")


def _vector3(value, name):
    if unit.is_quantity(value):
        value = value.value_in_unit(unit.nanometer)
    value = [float(v) for v in value]
    if len(value) != 3 or not all(map(math.isfinite, value)):
        raise ValueError(f"{name} needs three finite coordinates (nm)")
    return value


class _FrameKernel:
    """The template's alignment and the gradient through it (native plummFrame*)."""

    def __init__(self, spec):
        weights = np.array(spec["frame_weights"])
        self.weights = weights/weights.sum()
        reference = np.array(spec["frame_reference"])
        self.center = self.weights @ reference
        self.reference = reference-self.center
        self.pbc = spec["frame_pbc"]

    def align(self, x, box):
        """(c, M, state): the template's centre and the rotation M bringing the reference onto it."""
        x = np.array(x, dtype=float)
        if self.pbc and len(x) > 1:
            x = np.concatenate([x[:1], x[0]+np.cumsum(_minimum_image(x[1:]-x[:-1], box), axis=0)])
        a = self.weights
        c = a @ x
        rr01 = np.einsum("i,ia,ib->ab", a, x-c, self.reference)
        values, vectors = np.linalg.eigh(np.einsum("ab,ijab->ij", rr01, _DM))
        q = vectors[:, 0]
        return c, np.einsum("i,abij,j->ab", q, _DR, q), (values, vectors)

    def gradient(self, state, g_rotation, g_center):
        """Derivatives with respect to the template atoms, from those with respect to M and c."""
        values, vectors = state
        q = vectors[:, 0]
        dq_dm = np.einsum("jl,il,l,k->ijk", vectors[:, 1:], vectors[:, 1:], 1/(values[0]-values[1:]), q)
        dq_drr01 = np.einsum("ijk,jkab->iab", dq_dm, _DM)
        d_dq = 2*np.einsum("ab,abij,j->i", g_rotation, _DR, q)
        d_drr01 = np.einsum("i,iab->ab", d_dq, dq_drr01)
        # rr01 = sum_i a_i (x_i-c) ref_i does not depend on c, as the reference is centred with the same weights.
        return self.weights[:, None]*(self.reference @ d_drr01.T+g_center)


class _FrameCVKernel:
    """Value and derivatives of a FrameDistance or FrameCoordination for the CV's particles (picklable)."""

    def __init__(self, spec):
        self.spec = spec
        self.frame = _FrameKernel(spec)
        self.n_frame = spec["frame_atoms"]
        self.origin = np.array(spec["origin"])
        self.pbc = spec["pbc"]
        self._context = None

    def __getstate__(self):
        return dict(self.__dict__, _context=None)

    def _expression(self, components):
        """The expression and its gradient at the fitted-frame components, by OpenMM's Lepton (a one-particle
        CustomExternalForce on the Reference platform)."""
        if self._context is None:
            system = mm.System()
            system.addParticle(1.0)
            force = mm.CustomExternalForce(self.spec["expression"])
            force.addParticle(0, [])
            system.addForce(force)
            self._context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
        self._context.setPositions([mm.Vec3(*components)])
        state = self._context.getState(getEnergy=True, getForces=True)
        return (state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                -state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)[0])

    def evaluate(self, positions, box=None):
        x = np.asarray(positions, dtype=float)
        if (self.pbc or self.frame.pbc) and box is None:
            raise ValueError("pbc=True needs periodic box vectors")
        n_frame = self.n_frame
        c, M, state = self.frame.align(x[:n_frame], box)
        u = self.origin-self.frame.center
        origin = M @ u+c
        derivatives = np.zeros_like(x)
        if self.spec["mode"] == 0:
            members = np.array(self.spec["point_members"])
            weights = np.array(self.spec["point_weights"])
            p = x[members]
            if self.spec["point_pbc"] and len(p) > 1:
                p = np.concatenate([p[:1], p[0]+np.cumsum(_minimum_image(p[1:]-p[:-1], box), axis=0)])
            point = weights @ p
            d = point-origin
            if self.pbc:
                d = _minimum_image(d[None], box)[0]
            components = M.T @ d
            value, gradient = self._expression(components)
            h = M @ gradient  # d(value)/d(point) in the lab frame
            np.add.at(derivatives, members, np.outer(weights, h))
            g_rotation = np.outer(d, gradient)-np.outer(h, u)
            g_center = -h
        else:
            partners = np.array(self.spec["partners"])
            d = x[partners]-origin
            if self.pbc:
                d = _minimum_image(d, box)
            switch = RationalSwitch(*self.spec["switch"][:4], d_max=self.spec["switch"][4] or None)
            s, dfunc = switch.calculate_sqr(np.einsum("ij,ij->i", d, d))
            value = float(s.sum())
            g = dfunc[:, None]*d
            np.add.at(derivatives, partners, g)
            h = -g.sum(axis=0)  # d(value)/d(origin) in the lab frame
            g_rotation = np.outer(h, u)
            g_center = h
        derivatives[:n_frame] += self.frame.gradient(state, g_rotation, g_center)
        return value, derivatives

    def __call__(self, state):
        positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        box = (state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
               if self.pbc or self.frame.pbc else None)
        value, derivatives = self.evaluate(positions, box)
        return value, -derivatives


class _FrameCV(NativeStandIn, cvpack.CollectiveVariable, mm.PythonForce):
    """A CV of positions in a FittedFrame; its particles are the template's atoms, then the others."""

    def _build(self, frame, others, spec, name, cv_unit, args):
        particles = list(frame.atoms)+[a for a in dict.fromkeys(others) if a not in frame.atoms]
        local = {atom: i for i, atom in enumerate(particles)}
        spec = dict(frame._spec(), **spec)
        if spec["mode"] == 0:
            spec["point_members"] = [local[a] for a in spec["point_members"]]
        else:
            spec["partners"] = [local[a] for a in spec["partners"]]
        super().__init__(_FrameCVKernel(spec))
        self.setParticles(particles)
        self.setUsesPeriodicBoundaryConditions(spec["pbc"] or spec["frame_pbc"])
        self._particles, self._spec = particles, spec
        self._registerCV(name, cv_unit, **args)

    def _native_spec(self):
        from . import native
        return dict(kind=native.FRAME_CV, atoms=list(self._particles), **self._spec)


class FrameDistance(_FrameCV):
    r"""A function of the components of ``point`` − ``origin`` in a :class:`FittedFrame`.

    PLUMED's ``FIT_TO_TEMPLATE``, ``o: FIXEDATOM AT=origin``, ``d: DISTANCE ATOMS=o,point COMPONENTS`` and,
    for ``expression``, a ``MATHEVAL`` of ``d.x``, ``d.y`` and ``d.z`` (Lepton syntax in ``x``, ``y``, ``z``,
    with ``step``): ``"z"``, ``"sqrt(x*x+y*y)"``, or a funnel. ``origin`` is fixed in the fitted frame (nm);
    ``point`` is an atom or a :class:`Center`. The distance is the minimum image unless ``pbc=False``.
    """

    def __init__(self, frame, origin, point, expression, *, pbc=True, unit=unit.nanometer, name="frame_distance"):
        frame = _frame(frame)
        origin = _vector3(origin, "origin")
        if isinstance(point, dict):
            point = Center(**point)
        if isinstance(point, Center):
            total = sum(point.weights)
            members, weights = point.atoms, [w/total for w in point.weights]
        else:
            members, weights = [int(point)], [1.0]
        spec = dict(mode=0, origin=origin, expression=str(expression), pbc=bool(pbc),
                    point_members=members, point_weights=weights,
                    point_pbc=bool(pbc) and isinstance(point, Center))
        args = dict(frame=frame.as_dict(), origin=origin,
                    point=point.as_dict() if isinstance(point, Center) else int(point), expression=str(expression),
                    pbc=bool(pbc), unit=unit)
        self._build(frame, members, spec, name, unit, args)

    def _identity_range(self):
        return (-1e3, 1e3)


class FrameCoordination(_FrameCV):
    r"""PLUMED's ``COORDINATION GROUPA=o GROUPB=group`` for a point ``o`` fixed in a :class:`FittedFrame`
    (``FIXEDATOM AT=origin`` after ``FIT_TO_TEMPLATE``): :math:`\sum_j s(|x_j - o|)` with a
    :class:`RationalSwitch`, evaluated from :math:`r^2` as COORDINATION does, minimum images unless
    ``pbc=False``. ``NLIST`` is an approximation of this sum (see :class:`Coordination`)."""

    def __init__(self, frame, origin, group, *, switch, pbc=True, name="frame_coordination"):
        frame = _frame(frame)
        origin = _vector3(origin, "origin")
        switch = _switch(switch)
        group = [int(a) for a in group]
        if not group or len(set(group)) != len(group):
            raise ValueError("group needs distinct atom indices")
        spec = dict(mode=1, origin=origin, pbc=bool(pbc), partners=group, switch=switch.parameters())
        args = dict(frame=frame.as_dict(), origin=origin, group=group, switch=switch.as_dict(), pbc=bool(pbc))
        self._build(frame, group, spec, name, unit.dimensionless, args)

    def _identity_range(self):
        return (-1.0, len(self._spec["partners"])+1.0)


FrameDistance.registerTag("!plumm.FrameDistance")
FrameCoordination.registerTag("!plumm.FrameCoordination")
