"""Restoring a context checkpoint into a system with a barostat.

OpenMM's CUDA MonteCarloBarostat keeps per-molecule atom lists for the atom order the Context was created with, and a
checkpoint of a long run stores a different (reordered) atom order: after Context.loadCheckpoint the first barostat move
reads outside those lists (a segmentation fault, or NaN coordinates on some GPUs) once the stored order has moved far
from the initial one, as it does over a long run. The Context is therefore rebuilt from the restored state (positions,
velocities, box, step, time, parameters), which starts from the initial atom order.

The rebuilt Context continues the same state, not the same random-number stream (a Langevin integrator seeded from the
checkpoint step instead), so a restart of an NPT run is statistically, not bitwise, a continuation of the original.
Systems without a barostat keep the exact binary restore.
"""

import openmm as mm

_BAROSTATS = tuple(getattr(mm, name) for name in ("MonteCarloBarostat", "MonteCarloAnisotropicBarostat",
                                                  "MonteCarloMembraneBarostat", "MonteCarloFlexibleBarostat")
                   if hasattr(mm, name))


def is_barostat(force):
    """OpenMM's barostats, and any other force that sets a pressure: a plugin's, such as cuPotential's
    nv.MonteCarloBarostat, which is not a subclass of OpenMM's (every barostat has getDefaultPressure)."""
    return isinstance(force, _BAROSTATS) or callable(getattr(force, "getDefaultPressure", None))


def has_barostat(system):
    return any(is_barostat(force) for force in system.getForces())


def rebuild_context_from_state(simulation):
    """Rebuild simulation.context from its current state; the caller then pushes every bias's data into it again."""
    context, integrator = simulation.context, simulation.integrator
    state = context.getState(getPositions=True, getVelocities=True, getParameters=True)
    step, time = context.getStepCount(), state.getTime()
    if hasattr(integrator, "setRandomNumberSeed"):
        # Not the integrator's own seed again: a restart would repeat the noise of the start of the run.
        integrator.setRandomNumberSeed((integrator.getRandomNumberSeed()+7919*(step+1)) % 2**31)
    context.reinitialize()
    context.setStepCount(step)
    context.setTime(time)
    context.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    context.setPositions(state.getPositions())
    context.setVelocities(state.getVelocities())
    for name, value in state.getParameters().items():
        context.setParameter(name, value)
