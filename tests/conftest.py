import gc
import os

import openmm as mm
from openmm import app, unit
import pytest


@pytest.fixture(params=["Reference"]+(["CUDA"] if os.getenv("PLUMM_TEST_CUDA") == "1" else []))
def platform_name(request):
    # Explicit CUDA validation fails, rather than skips, on a broken GPU setup.
    return request.param


@pytest.fixture(autouse=True)
def _release_contexts():
    # Free OpenMM Contexts promptly; the CUDA tests create hundreds of them.
    yield
    gc.collect()


def require_native():
    """Skip without the compiled tracker, unless PLUMM_TEST_NATIVE=1 requires it."""
    from plumm import native
    if not native.available():
        if os.getenv("PLUMM_TEST_NATIVE") == "1":
            native.load()  # Raise the build diagnostic.
        pytest.skip("native tracker not built (set PLUMM_TEST_NATIVE=1 to require it)")


def make_simulation(system, positions, platform_name="Reference", dt=0.001, langevin=False):
    integrator = (mm.LangevinMiddleIntegrator(300, 1, dt) if langevin else mm.VerletIntegrator(dt))
    if langevin:
        integrator.setRandomNumberSeed(123)
    properties = {"Precision": "double", "DeterministicForces": "true"} if platform_name == "CUDA" else {}
    sim = app.Simulation(app.Topology(), system, integrator,
                         mm.Platform.getPlatformByName(platform_name), properties)
    sim.context.setPositions(positions)
    sim.context.setVelocitiesToTemperature(300*unit.kelvin, 5)
    return sim
