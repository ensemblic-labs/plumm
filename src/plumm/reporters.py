"""PLUMED PRINT-style reporting for native static biases."""

from openmm import unit

from .io import TableWriter, periodic_metadata
from .variables import positive_int


class COLVARReporter:
    """OpenMM reporter for a HarmonicRestraint (or another PLUMM force).

    ``initialize(simulation)`` writes the initial row, as PLUMED does at step
    zero. Then append to ``simulation.reporters`` and call Simulation.step().
    Close the reporter after the run. File creation is exclusive.
    """

    def __init__(self, path, bias, report_interval=500):
        self.bias = bias
        self.report_interval = positive_int(report_interval, "report_interval")
        variables = bias.variables
        self._writer = TableWriter(path, ["time", *(v.name for v in variables), bias.label+".bias"],
                                   periodic_metadata(variables), fmt=" %f")

    def describeNextReport(self, simulation):
        return dict(steps=self.report_interval-simulation.currentStep % self.report_interval,
                    periodic=None, include=[])

    def initialize(self, simulation):
        self.report(simulation, simulation.context.getState())

    def report(self, simulation, state):
        values = [v.normalize(value) for v, value in zip(
            self.bias.variables, self.bias.force.getCollectiveVariableValues(simulation.context))]
        energy = simulation.context.getState(energy=True, groups={self.bias.force.getForceGroup()}).getPotentialEnergy()
        self._writer.write([state.getTime().value_in_unit(unit.picosecond), *values,
                            energy.value_in_unit(unit.kilojoule_per_mole)])

    def close(self):
        self._writer.close()
