"""plumm.production worker for tests/test_production.py; run under mpirun with two ranks.

    production_worker.py straight DIR     run to 300 steps, a checkpoint every 100
    production_worker.py staged DIR       rehearse: a checkpoint, a kill mid-chunk, a resume to 300 steps
    production_worker.py extend DIR N     run (or resume) to N steps
    production_worker.py refuse DIR       a resume of DIR must raise KnownBadCodeError on every rank
    production_worker.py accept DIR N     resume to N steps accepting every missing fix
    production_worker.py settings DIR     a resume with another seed must raise ValueError
    production_worker.py broken DIR       a resume of DIR must raise RunCheckError before integrating
    production_worker.py corrupt DIR      rank 0's bias deposits twice at step 150: the checkpoint at 200 stops

The replicas are those of hrex_worker.py (alanine dipeptide, OPES on one torsion each, Langevin, Reference).
"""
from pathlib import Path
import sys

from mpi4py import MPI

from hrex_worker import OPTIONS, build
from plumm import production
from plumm.doctor import RunCheckError
from plumm import provenance
from plumm.provenance import Fix, KnownBadCodeError

# The result-affecting fix of tests/test_production.py.
provenance.FIXES = (Fix("example-fix", "0.0.0", "an example result-affecting fix"),)


class Duplicate:
    """Makes a bias process one step twice, with its own check of that switched off: an error the run doctor must
    find in the tables."""

    def __init__(self, bias, step):
        self.bias, self.step = bias, step

    def describeNextReport(self, simulation):
        steps = self.step-simulation.currentStep
        return (steps if steps > 0 else 10**9, False, False, False, False)

    def report(self, simulation, state):
        if simulation.currentStep == self.step:
            self.bias._deposited_step = -1
            self.bias._events(simulation, self.step, False)
            self.bias._deposited_step = -1


def main():
    comm = MPI.COMM_WORLD
    rank, mode, base = comm.rank, sys.argv[1], Path(sys.argv[2])
    quiet = dict(OPTIONS, log=None)

    def replica(rank, append):
        return build(rank, base, langevin=True, append=append)

    def corrupted(rank, append):
        simulation, bias = replica(rank, append)
        if rank == 0:
            simulation.reporters.append(Duplicate(bias, 150))
        return simulation, bias

    if mode == "straight":
        result = production.run(replica, base, steps=300, checkpoint_interval=100, **quiet)
        assert result["step"] == 300 and result["attempts"] == [8] and result["report"].ok, result
    elif mode == "staged":
        result = production.rehearse(replica, base, checkpoint_interval=100, **quiet)
        assert result["step"] == 300 and result["report"].ok, result
    elif mode in ("extend", "accept"):
        steps = int(sys.argv[3])
        accept = [fix.name for fix in provenance.FIXES] if mode == "accept" else ()
        result = production.run(replica, base, steps=steps, checkpoint_interval=100, accept=accept, **quiet)
        assert result["step"] == steps
    elif mode in ("refuse", "settings", "broken"):
        error, options = dict(refuse=(KnownBadCodeError, quiet), settings=(ValueError, dict(quiet, seed=43)),
                              broken=(RunCheckError, quiet))[mode]
        try:
            production.run(replica, base, steps=400, checkpoint_interval=100, **options)
        except error as caught:
            print(f"rank {rank}: {type(caught).__name__}: {caught}", flush=True)
        else:
            raise AssertionError(f"{error.__name__} not raised")
    elif mode == "corrupt":
        try:
            production.run(corrupted, base, steps=400, checkpoint_interval=100, **quiet)
        except RunCheckError as caught:
            assert "one-per-pace" in [f.check for f in caught.report.errors], caught
            print(f"rank {rank}: stopped: {caught}", flush=True)
        else:
            raise AssertionError("RunCheckError not raised")
        assert production.read_manifest(base)["segments"][-1]["end_step"] == 200
    else:
        raise ValueError(mode)
    if rank == 0:
        print("PASS", mode, flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        MPI.COMM_WORLD.Abort(1)
