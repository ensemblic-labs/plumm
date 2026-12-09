"""CVPack collective variables and explicit grid definitions."""

from dataclasses import dataclass
import math
import re

import cvpack
import numpy as np
import openmm as mm
from openmm import unit


def scalar(value, target_unit):
    result = float(value.value_in_unit(target_unit) if unit.is_quantity(value) else value)
    if not math.isfinite(result):
        raise ValueError("Parameters must be finite")
    return result


def positive_int(value, name):
    if isinstance(value, bool) or int(value) != value or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


@dataclass(frozen=True)
class Variable:
    """A CVPack CV, Gaussian width, and finite interpolation interval.

    Bare numbers use the CV's native MD unit (nm, radians, etc.). Periodic
    bounds are inferred from CVPack and cannot be changed. Grid points include
    both endpoints; periodic endpoints represent the same point. sigma may be
    None for methods without kernels (ExtendedABF, restraints); grid_points is
    then required.
    """

    cv: cvpack.CollectiveVariable
    sigma: object
    minimum: object
    maximum: object
    grid_points: int | None = None

    def __post_init__(self):
        if not isinstance(self.cv, cvpack.CollectiveVariable):
            raise TypeError("cv must be a CVPack CollectiveVariable")
        name = self.cv.getName()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) or name in {
            "time", "height", "biasf", "clock"
        } or name.startswith("sigma_"):
            raise ValueError("CV name must be an identifier, not a reserved HILLS field")
        for key in ("sigma", "minimum", "maximum"):
            if key != "sigma" or self.sigma is not None:
                object.__setattr__(self, key, scalar(getattr(self, key), self.cv.getUnit()))
        if (self.sigma is not None and self.sigma <= 0) or self.maximum <= self.minimum:
            raise ValueError("Require sigma > 0 and maximum > minimum")
        bounds = self.cv.getPeriodicBounds()
        if bounds is not None:
            actual = [scalar(x, self.cv.getUnit()) for x in bounds]
            if not np.allclose(actual, [self.minimum, self.maximum], atol=1e-12, rtol=0):
                raise ValueError("Grid bounds must match CVPack periodic bounds")
            if self.sigma is not None and math.sqrt(12.5)*self.sigma >= (self.maximum-self.minimum)/2:
                raise ValueError("Periodic sigma is too broad for a single minimum-image hill")
        points = self.grid_points
        if points is None:
            if self.sigma is None:
                raise ValueError("Without sigma, give grid_points")
            points = max(8, math.ceil(5*(self.maximum-self.minimum)/self.sigma)+1)
        points = positive_int(points, "grid_points")
        if points < 4:
            raise ValueError("At least four grid points are required")
        object.__setattr__(self, "grid_points", points)
        # Snapshot and clone CVs to avoid OpenMM Force ownership conflicts.
        object.__setattr__(self, "_xml", mm.XmlSerializer.serialize(self.cv))
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_periodic", bounds is not None)

    @property
    def name(self):
        return self._name

    @property
    def periodic(self):
        return self._periodic

    @property
    def axis(self):
        return np.linspace(self.minimum, self.maximum, self.grid_points)

    def clone_force(self):
        # plumm.RMSD substitutes its compiled force when the native backend is built.
        native = getattr(self.cv, "_native_force", None)
        force = native() if native is not None else None
        return force if force is not None else mm.XmlSerializer.deserialize(self._xml)

    def difference(self, value, center):
        delta = np.asarray(value)-center
        if self.periodic:
            width = self.maximum-self.minimum
            delta = (delta+width/2) % width-width/2
        return delta

    def normalize(self, value):
        """Use PLUMED's half-open periodic interval, including +pi -> -pi."""
        if self.periodic:
            return self.minimum+(value-self.minimum) % (self.maximum-self.minimum)
        return value

    def metadata(self):
        return dict(name=self.name, sigma=self.sigma, minimum=self.minimum,
                    maximum=self.maximum, grid_points=self.grid_points,
                    periodic=self.periodic, cv_xml=self._xml)


def attach_force(system, force):
    if isinstance(force, mm.CustomCVForce) and not system.usesPeriodicBoundaryConditions() and any(
            (isinstance(cv, mm.PythonForce) or type(cv) is mm.Force) and cv.usesPeriodicBoundaryConditions()
            for cv in map(force.getCollectiveVariable, range(force.getNumCollectiveVariables()))):
        # OpenMM would hand plumm.RMSD's molecule rebuild its default box vectors.
        raise ValueError("A CV uses periodic boundary conditions but the System is not periodic "
                         "(for plumm.RMSD, pass pbc=False)")
    occupied = {f.getForceGroup() for f in system.getForces()}
    # Reciprocal-space groups also contribute energy independently.
    for f in system.getForces():
        if isinstance(f, mm.NonbondedForce) and f.getReciprocalSpaceForceGroup() >= 0:
            occupied.add(f.getReciprocalSpaceForceGroup())
    available = set(range(32))-occupied
    if not available:
        raise ValueError("No unused OpenMM force group available")
    force.setForceGroup(max(available))
    system.addForce(force)
