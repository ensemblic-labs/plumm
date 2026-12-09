"""Integration between bias events, shared by every driving bias and by BiasStack."""


def drive(biases, simulation, steps, hold=False):
    """Advance ``simulation`` by ``steps`` under ``biases``, stopping at each bias's events.

    Each bias says where it next needs to stop (_drive_next); the Simulation
    integrates to the nearest of those, then every bias due there processes
    its events in list order, as PLUMED updates its actions in input order
    after all of them were calculated. With hold, the last step's events are
    kept for the next call (replica exchange: see GridBias._hold).
    """
    if isinstance(steps, bool) or int(steps) != steps or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    fresh = []
    for bias in biases:
        fresh.append(bias._simulation is None)
        bias._bind(simulation)
    begun = []
    try:
        for bias, first in zip(biases, fresh):
            begun.append(bias)
            bias._drive_begin(simulation, first)
        target = simulation.currentStep+int(steps)
        while simulation.currentStep < target:
            current = simulation.currentStep
            stops = [bias._drive_next(simulation, target) for bias in biases]
            next_step = min(stops)
            _integrate(biases, simulation, next_step-current)
            for bias in biases:
                bias._last_step = simulation.currentStep
            for bias, stop in zip(biases, stops):
                if stop != next_step:
                    continue
                if next_step == target and hold:
                    bias._drive_hold()
                else:
                    bias._drive_events(simulation, next_step)
    finally:
        for bias in begun:
            bias._drive_end(simulation)


def _integrate(biases, simulation, steps):
    """Integrate ``steps``; the native forces must not process the last of them by themselves.

    A native force processes a step (deposits, samples) at its first evaluation. The integrator evaluates the
    steps before the last; the Simulation's reporters then evaluate the energy at the last one, which belongs to
    the events of drive() (or, held, to the exchange's release, which processes it again). So the step before the
    last is processed explicitly, and the last integration step runs with step processing paused.
    """
    forces = [] if biases[0]._walkers is not None else [f for b in biases for f in b._stepping_forces()]
    if not forces or steps == 0:
        biases[0]._integrate(simulation, steps)
        return
    context = simulation.context
    biases[0]._integrate(simulation, steps-1)
    for force in forces:
        force.processCurrentStep(context)
        force.setActive(context, False)
    try:
        biases[0]._integrate(simulation, 1)
    finally:
        for force in forces:
            force.setActive(context, True, True)
