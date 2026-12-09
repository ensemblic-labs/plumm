"""PLUMM CVs evaluated in Python (OpenMM's PythonForce), or by a compiled stand-in when the native backend is built."""

import openmm as mm
from openmm import unit


class NativeStandIn:
    """For a ``cvpack.CollectiveVariable`` that is also an ``mm.PythonForce``.

    Subclasses provide ``_native_spec()`` (a plumm.native CV spec) and ``_identity_range()`` (bounds of the
    CV's values). With the native backend built, ``addToSystem`` adds a compiled CVBiasForce whose energy is
    the CV instead of this PythonForce, and every PLUMM bias evaluates the CV natively from the spec.
    """

    # Tests set this to compare the Python evaluation with the native one.
    _use_native = True

    def addToSystem(self, system, setUnusedForceGroup=True):
        if self.usesPeriodicBoundaryConditions() and not system.usesPeriodicBoundaryConditions():
            # OpenMM would hand the CV its default box vectors.
            raise ValueError("pbc=True needs a periodic System (no force in it uses periodic boundary "
                             "conditions); pass pbc=False")
        force = self._native_force()
        if force is None:
            super().addToSystem(system, setUnusedForceGroup)
            return
        # The compiled force stands in for this one; getValue reads the energy of its force group.
        if setUnusedForceGroup:
            self._setUnusedForceGroup(system)
        force.setForceGroup(self.getForceGroup())
        system.addForce(force)
        self._stand_in = True

    def getValue(self, context, allowReinitialization=False):
        if not getattr(self, "_stand_in", False):
            return super().getValue(context, allowReinitialization)
        group = self.getForceGroup()
        if sum(f.getForceGroup() == group for f in context.getSystem().getForces()) != 1:
            raise RuntimeError(f"The {type(self).__name__} must be the only force in its force group "
                               "(addToSystem's default)")
        energy = context.getState(getEnergy=True, groups={group}).getPotentialEnergy()
        return unit.Quantity(energy.value_in_unit(unit.kilojoule_per_mole), self.getUnit())

    def _native_force(self):
        """A compiled force whose energy is the CV, or None without the native backend.

        It is a CVBiasForce whose bias is the identity, V(s) = s, on a grid wide enough for any
        configuration (a natural cubic spline through linear values is that line).
        """
        if not self._use_native:
            return None
        from . import native
        if not native.available():
            return None
        low, high = self._identity_range()
        grid = ([4], [low], [high], [low+(high-low)*k/3 for k in range(4)], False)
        # From the registered arguments only: this object may belong to a System by now.
        return mm.XmlSerializer.deserialize(native.force_xml([self._native_spec()], self._args["name"], grid=grid))
