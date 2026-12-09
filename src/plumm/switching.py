"""PLUMED's switching-function CVs: COORDINATION and CONTACTMAP, with RATIONAL switching functions."""

import math

import cvpack
import numpy as np
import openmm as mm
from openmm import unit

from ._standin import NativeStandIn

_EPSILON = np.finfo(float).eps  # PLMD::epsilon
_BIG = np.finfo(float).max


def _length(value, name):
    if unit.is_quantity(value):
        value = value.value_in_unit(unit.nanometer)
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _fastpow(base, exp):
    """Tools::fastpow, elementwise: base**exp by squaring, in PLUMED's order of operations."""
    result = np.ones_like(base)
    while exp:
        if exp & 1:
            result = result*base
        exp >>= 1
        base = base*base
    return result


class RationalSwitch:
    r"""PLUMED's ``SWITCH={RATIONAL R_0=r_0 D_0=d_0 NN=nn MM=mm D_MAX=d_max}``.

    .. math::

        s(r) = \frac{1 - x^{n}}{1 - x^{m}}, \qquad x = \frac{r - d_0}{r_0},

    and :math:`s = 1` for :math:`r \le d_0`. ``mm=0`` means ``2*nn`` (PLUMED's default, as ``nn=6``). With
    ``d_max``, :math:`s = 0` beyond it and, as PLUMED, the function is stretched and shifted so that it goes
    from 1 at :math:`r = 0` to 0 at :math:`d_{max}`. Values are evaluated as PLUMED 2.10 does, including its
    expansion near :math:`x = 1` and, for COORDINATION, its evaluation from :math:`r^2`.

    Lengths are nm (or Quantities). The function must decay (``nn < mm``).
    """

    def __init__(self, r_0, d_0=0.0, nn=6, mm=0, d_max=None):
        r_0, d_0 = _length(r_0, "r_0"), _length(d_0, "d_0")
        d_max = None if d_max is None else _length(d_max, "d_max")
        for name, value in (("nn", nn), ("mm", mm)):
            if isinstance(value, bool) or int(value) != value or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        nn, mm = int(nn), int(mm)
        if r_0 <= 0 or d_0 < 0 or nn < 1:
            raise ValueError("RATIONAL needs r_0 > 0, d_0 >= 0 and nn >= 1")
        if (mm or 2*nn) <= nn:
            raise ValueError("RATIONAL needs nn < mm (mm=0 means 2*nn): the switching function must decay")
        if d_max is not None and d_max <= d_0:
            raise ValueError("d_max must exceed d_0")
        self.r_0, self.d_0, self.nn, self.mm, self.d_max = r_0, d_0, nn, mm, d_max
        self._prepare()

    def _prepare(self):
        """plummPrepareSwitch (native/include/PlummCVBiasKernels.h)."""
        nn, mm = self.nn, self.mm or 2*self.nn
        self._m = mm
        self._invr0 = 1.0/self.r_0
        self._invr0_2 = self._invr0*self._invr0
        self._dmax = self.d_max if self.d_max is not None else _BIG
        self._dmax_2 = self._dmax*self._dmax if self._dmax < math.sqrt(_BIG) else _BIG
        self._stretch, self._shift = 1.0, 0.0
        self._simplified = 2*nn == mm
        self._fast = nn % 2 == 0 and mm % 2 == 0 and self.d_0 == 0.0
        self._pre_res = nn/mm
        self._pre_dfunc = 0.5*nn*(nn-mm)/mm
        self._pre_sec_dev = (nn*(mm*mm-3.0*mm*(-1+nn)+nn*(-3+2*nn)))/(6.0*mm)
        if self._fast:
            nnf, mmf = nn//2, mm//2
            self._pre_dfunc_f = 0.5*nnf*(nnf-mmf)/mmf
            self._pre_sec_dev_f = (nnf*(mmf*mmf-3.0*mmf*(-1+nnf)+nnf*(-3+2*nnf)))/(6.0*mmf)
        if self.d_max is not None:
            s0 = self.calculate(0.0)[0]
            sd = self.calculate(self.d_max)[0]
            self._stretch = 1.0/(s0-sd)
            self._shift = -sd*self._stretch

    def _rational(self, rdist, n, m, dfunc0, sec_dev):
        """rational::doRational: (1-x^n)/(1-x^m) and its derivative."""
        if self._simplified:
            r_n = _fastpow(rdist, n-1)
            result = 1.0/(1.0+r_n*rdist)
            return result, -n*r_n*result*result
        near = (rdist > 1.0-5.0e10*_EPSILON) & (rdist < 1.0+5.0e10*_EPSILON)
        r_n, r_m = _fastpow(rdist, n-1), _fastpow(rdist, m-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            iden = 1.0/(1.0-r_m*rdist)
            result = (1.0-r_n*rdist)*iden
            dfunc = ((m*result*r_m)-(n*r_n))*iden
        x = rdist-1.0
        result = np.where(near, self._pre_res+x*(dfunc0+0.5*x*sec_dev), result)
        dfunc = np.where(near, dfunc0+x*sec_dev, dfunc)
        return result, dfunc

    def calculate(self, r):
        """PLUMED's calculate: (s(r), (ds/dr)/r), elementwise."""
        r = np.asarray(r, dtype=float)
        res, dfunc = np.zeros_like(r), np.zeros_like(r)
        inside = r <= self._dmax
        rdist = (r-self.d_0)*self._invr0
        positive = inside & (rdist > 0)
        res[inside] = 1.0
        if np.any(positive):
            value, derivative = self._rational(rdist[positive], self.nn, self._m, self._pre_dfunc, self._pre_sec_dev)
            res[positive] = value
            dfunc[positive] = derivative*self._invr0/r[positive]
        res[inside] = res[inside]*self._stretch+self._shift
        dfunc[inside] *= self._stretch
        return res, dfunc

    def calculate_sqr(self, r2):
        """PLUMED's calculateSqr: from the squared distance, in x^2 on PLUMED's fast path."""
        r2 = np.asarray(r2, dtype=float)
        if not self._fast:
            return self.calculate(np.sqrt(r2))
        res, dfunc = np.zeros_like(r2), np.zeros_like(r2)
        inside = r2 <= self._dmax_2
        if np.any(inside):
            value, derivative = self._rational(r2[inside]*self._invr0_2, self.nn//2, self._m//2, self._pre_dfunc_f,
                                               self._pre_sec_dev_f)
            res[inside] = value*self._stretch+self._shift
            dfunc[inside] = derivative*2*self._invr0_2*self._stretch
        return res, dfunc

    def parameters(self):
        """[r_0, d_0, nn, mm, d_max (0: none)], as the native force stores them."""
        return [self.r_0, self.d_0, self.nn, self.mm, self.d_max or 0.0]

    def as_dict(self):
        return dict(r_0=self.r_0, d_0=self.d_0, nn=self.nn, mm=self.mm, d_max=self.d_max)

    def plumed(self):
        """The PLUMED switching-function keyword value."""
        text = f"{{RATIONAL R_0={self.r_0!r} D_0={self.d_0!r} NN={self.nn} MM={self.mm}"
        return text+(f" D_MAX={self.d_max!r}}}" if self.d_max is not None else "}")

    def __eq__(self, other):
        return isinstance(other, RationalSwitch) and self.parameters() == other.parameters()

    def __hash__(self):
        return hash(tuple(self.parameters()))

    def __repr__(self):
        return f"RationalSwitch({', '.join(f'{k}={v!r}' for k, v in self.as_dict().items())})"


def _switch(value):
    if isinstance(value, RationalSwitch):
        return value
    if isinstance(value, dict):
        return RationalSwitch(**value)
    raise TypeError("switching functions must be RationalSwitch objects")


class Center:
    """PLUMED's CENTER (a virtual atom) for a COORDINATION group or a CONTACTMAP pair.

    The weighted centre of ``atoms``: weights (default equal, PLUMED's geometric centre) normalized to sum to
    one. In a CV with ``pbc``, the atoms are first made whole in their order, each at the minimum image of the
    previous one, as CENTER does unless NOPBC.
    """

    def __init__(self, atoms, weights=None):
        atoms = [int(i) for i in atoms]
        if not atoms or len(set(atoms)) != len(atoms) or min(atoms) < 0:
            raise ValueError("a Center needs distinct nonnegative atom indices")
        weights = [1.0]*len(atoms) if weights is None else [float(w) for w in weights]
        if len(weights) != len(atoms) or not all(math.isfinite(w) for w in weights) or sum(weights) == 0:
            raise ValueError("a Center needs one finite weight per atom, not summing to zero")
        self.atoms, self.weights = atoms, weights

    def as_dict(self):
        return dict(atoms=self.atoms, weights=self.weights)

    def _key(self):
        total = sum(self.weights)
        return ("center", tuple(self.atoms), tuple(w/total for w in self.weights))

    def __repr__(self):
        return f"Center({self.atoms!r}, {self.weights!r})"


def _point(value):
    if isinstance(value, Center):
        return value
    if isinstance(value, dict):
        return Center(**value)
    if isinstance(value, (bool, np.bool_)) or int(value) != value or value < 0:
        raise ValueError("points must be nonnegative atom indices or Center objects")
    return int(value)


def _key(point):
    return point._key() if isinstance(point, Center) else ("atom", point)


def _plain(point):
    return point.as_dict() if isinstance(point, Center) else point


def _minimum_image(d, box):
    """plummMinimumImage, for rows of d: OpenMM's lattice reduction (multiplying by the reciprocals of the box
    diagonal), then for a triclinic box the shortest of the 27 neighbouring images (PLUMED's Pbc::distance)."""
    recip = 1/np.diag(box)
    d = d-np.outer(np.floor(d[:, 2]*recip[2]+0.5), box[2])
    d = d-np.outer(np.floor(d[:, 1]*recip[1]+0.5), box[1])
    d[:, 0] -= np.floor(d[:, 0]*recip[0]+0.5)*box[0, 0]
    if box[1, 0] == 0 and box[2, 0] == 0 and box[2, 1] == 0:
        return d
    shifts = np.array([i*box[0]+j*box[1]+l*box[2] for i in (-1, 0, 1) for j in (-1, 0, 1) for l in (-1, 0, 1)])
    candidates = np.concatenate([d[:, None, :], d[:, None, :]+shifts[None]], axis=1)
    best = np.argmin(np.einsum("ijk,ijk->ij", candidates, candidates), axis=1)
    return candidates[np.arange(len(d)), best]


class _SwitchingKernel:
    """Value and derivatives of a switching sum (native plummSwitchingSumValue) for the CV's particles.

    A picklable callable: PythonForce saves it with XmlSerializer.
    """

    def __init__(self, terms, pbc):
        self.terms, self.pbc = terms, bool(pbc)
        self.switches = [RationalSwitch(*p[:4], d_max=p[4] or None) for p in terms["switches"]]
        self.centers = []
        starts, members, weights = terms["center_starts"], terms["center_members"], terms["center_weights"]
        for c in range(len(starts)-1):
            w = np.array(weights[starts[c]:starts[c+1]])
            self.centers.append((np.array(members[starts[c]:starts[c+1]]), w/w.sum()))
        self.pairs = np.array(terms["pairs"], dtype=int).reshape(-1, 2)
        self.pair_switches = np.array(terms["pair_switches"], dtype=int)
        self.weights = np.array(terms["pair_weights"], dtype=float)
        self.references = np.array(terms["pair_references"], dtype=float)

    def evaluate(self, positions, box=None):
        """(value, derivatives) at the particles' positions (n, 3), nm."""
        x = np.asarray(positions, dtype=float)
        n = len(x)
        if self.pbc and box is None:
            raise ValueError("pbc=True needs periodic box vectors")
        centers = []
        for members, w in self.centers:
            # CENTER: made whole in order, each member at the minimum image of the previous one: the first plus
            # the summed images of the steps before it.
            steps = x[members[1:]]-x[members[:-1]]
            if self.pbc and len(steps):
                steps = _minimum_image(steps, box)
            centers.append(x[members[0]]+w[1:] @ np.cumsum(steps, axis=0))
        points = np.concatenate([x, np.array(centers).reshape(-1, 3)])
        rows = np.where(self.pairs >= 0, self.pairs, n-self.pairs-1)
        d = points[rows[:, 1]]-points[rows[:, 0]]
        if self.pbc:
            d = _minimum_image(d, box)
        r2 = np.einsum("ij,ij->i", d, d)
        s, dfunc = np.zeros(len(d)), np.zeros(len(d))
        for k, switch in enumerate(self.switches):
            mask = self.pair_switches == k
            if self.terms["squared_distance"]:
                s[mask], dfunc[mask] = switch.calculate_sqr(r2[mask])
            else:
                s[mask], dfunc[mask] = switch.calculate(np.sqrt(r2[mask]))
        coord = self.weights*(s-self.references)
        factor = self.weights*dfunc
        if self.terms["cmdist"]:
            value = float(np.sum(coord*coord))
            factor = factor*2*coord
        else:
            value = float(np.sum(coord))
        gradient = np.zeros_like(points)
        np.add.at(gradient, rows[:, 1], factor[:, None]*d)
        np.add.at(gradient, rows[:, 0], -factor[:, None]*d)
        derivatives = gradient[:n]
        for c, (members, w) in enumerate(self.centers):
            derivatives[members] += np.outer(w, gradient[n+c])
        return value, derivatives

    def __call__(self, state):
        positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer) if self.pbc else None
        value, derivatives = self.evaluate(positions, box)
        return value, -derivatives


class _SwitchingCV(NativeStandIn, cvpack.CollectiveVariable, mm.PythonForce):
    """A sum over pairs of points of w*(s(r)-reference) (or of its square): PLUMED's COORDINATION and
    CONTACTMAP. Evaluated by the native backend when built, otherwise in Python."""

    def _build(self, pairs, switches, weights, references, squared_distance, cmdist, pbc, name, args):
        if not pairs:
            raise ValueError(f"{type(self).__name__} has no pairs")
        particles, slots, centers, center_index = [], {}, [], {}

        def code(point):
            if isinstance(point, Center):
                key = point._key()
                if key not in center_index:
                    center_index[key] = len(centers)
                    centers.append(point)
                    for atom in point.atoms:
                        slot(atom)
                return -center_index[key]-1
            return slot(point)

        def slot(atom):
            if atom not in slots:
                slots[atom] = len(particles)
                particles.append(atom)
            return slots[atom]

        codes = [code(p) for pair in pairs for p in pair]
        table = list(dict.fromkeys(switches))
        starts, members, member_weights = [0], [], []
        for center in centers:
            members += [slots[a] for a in center.atoms]
            member_weights += center.weights
            starts.append(len(members))
        terms = dict(center_starts=starts, center_members=members, center_weights=member_weights, pairs=codes,
                     pair_switches=[table.index(s) for s in switches], pair_weights=[float(w) for w in weights],
                     pair_references=[float(r) for r in references], switches=[s.parameters() for s in table],
                     squared_distance=bool(squared_distance), cmdist=bool(cmdist))
        if not all(map(math.isfinite, terms["pair_weights"]+terms["pair_references"])):
            raise ValueError("weights and references must be finite")
        super().__init__(_SwitchingKernel(terms, pbc))
        self.setParticles(particles)
        self.setUsesPeriodicBoundaryConditions(bool(pbc))
        self._particles, self._terms = particles, terms
        self._registerCV(name, unit.dimensionless, **args)

    def _native_spec(self):
        """The CV for plumm.native (CVBiasForce's switching sum)."""
        from . import native
        return dict(kind=native.SWITCHING_SUM, atoms=list(self._particles), pbc=self.usesPeriodicBoundaryConditions(),
                    **self._terms)

    def _identity_range(self):
        # Each switching function is in [0, 1], so each term lies between its values at 0 and 1.
        w, ref = np.array(self._terms["pair_weights"]), np.array(self._terms["pair_references"])
        ends = np.stack([w*(0-ref), w*(1-ref)])
        if self._terms["cmdist"]:
            return -1.0, float(np.sum(np.max(ends*ends, axis=0)))+1.0
        return float(np.sum(np.min(ends, axis=0)))-1.0, float(np.sum(np.max(ends, axis=0)))+1.0


class Coordination(_SwitchingCV):
    r"""PLUMED's ``COORDINATION``: :math:`\sum_{(i,j)} s(r_{ij})` over pairs of points.

    Pairs are as PLUMED forms them: every pair of distinct points of ``group_a`` when ``group_b`` is None
    (``GROUPA`` only); every point of ``group_a`` with every point of ``group_b`` (``GROUPB``); or the
    points of the two groups in order with ``pair=True`` (``PAIR``). A pair of the same point is skipped.
    Points are atom indices or :class:`Center` objects (PLUMED's ``CENTER`` virtual atoms). ``switch`` is a
    :class:`RationalSwitch`, evaluated from :math:`r^2` as COORDINATION does. Distances use the minimum
    image unless ``pbc=False`` (``NOPBC``).

    PLUMED's ``NLIST`` is an approximation of this sum (pairs beyond ``NL_CUTOFF`` at the last list update
    are dropped); with ``D_MAX`` well below ``NL_CUTOFF`` both are the same.
    """

    def __init__(self, group_a, group_b=None, *, switch, pair=False, pbc=True, name="coordination"):
        group_a = [_point(p) for p in group_a]
        group_b = None if group_b is None else [_point(p) for p in group_b]
        switch = _switch(switch)
        if not group_a or (group_b is not None and not group_b):
            raise ValueError("Coordination groups must not be empty")
        if group_b is None:
            if pair:
                raise ValueError("pair=True needs group_b")
            pairs = [(group_a[i], group_a[j]) for i in range(len(group_a)) for j in range(i+1, len(group_a))]
        elif pair:
            if len(group_a) != len(group_b):
                raise ValueError("pair=True needs groups of equal size")
            pairs = list(zip(group_a, group_b))
        else:
            pairs = [(a, b) for a in group_a for b in group_b]
        pairs = [(a, b) for a, b in pairs if _key(a) != _key(b)]
        n = len(pairs)
        args = dict(group_a=[_plain(p) for p in group_a],
                    group_b=None if group_b is None else [_plain(p) for p in group_b],
                    switch=switch.as_dict(), pair=bool(pair), pbc=bool(pbc))
        self._build(pairs, [switch]*n, [1.0]*n, [0.0]*n, True, False, pbc, name, args)


class ContactMap(_SwitchingCV):
    r"""PLUMED's ``CONTACTMAP`` with ``SUM`` (default) or ``CMDIST``.

    .. math::

        \sum_k w_k \left(s_k(r_k) - c_k\right)
        \quad\text{or, with cmdist,}\quad
        \sum_k \left[w_k \left(s_k(r_k) - c_k\right)\right]^2

    over the contacts ``pairs`` (two points each: atom indices or :class:`Center` objects), with one
    :class:`RationalSwitch` for all of them or one each (``SWITCHn``), weights :math:`w_k` (``WEIGHTn``,
    default 1) and references :math:`c_k` (``REFERENCEn``, default 0). The switching functions are evaluated
    from :math:`r`, as CONTACTMAP does. A ``COMBINE`` of single contacts with ``COEFFICIENTS`` (powers 1,
    parameters 0) is a ContactMap whose weights are the coefficients. Distances use the minimum image unless
    ``pbc=False`` (``NOPBC``).
    """

    def __init__(self, pairs, switches, *, weights=None, references=None, cmdist=False, pbc=True,
                 name="contactmap"):
        pairs = [tuple(_point(p) for p in pair) for pair in pairs]
        if any(len(pair) != 2 for pair in pairs):
            raise ValueError("each contact needs two points")
        n = len(pairs)
        if isinstance(switches, (RationalSwitch, dict)):
            switches = [switches]*n
        switches = [_switch(s) for s in switches]
        weights = [1.0]*n if weights is None else [float(w) for w in weights]
        references = [0.0]*n if references is None else [float(r) for r in references]
        if not len(switches) == len(weights) == len(references) == n:
            raise ValueError("switches, weights and references need one entry per contact")
        args = dict(pairs=[[_plain(p) for p in pair] for pair in pairs], switches=[s.as_dict() for s in switches],
                    weights=weights, references=references, cmdist=bool(cmdist), pbc=bool(pbc))
        self._build(pairs, switches, weights, references, False, cmdist, pbc, name, args)


Coordination.registerTag("!plumm.Coordination")
ContactMap.registerTag("!plumm.ContactMap")
