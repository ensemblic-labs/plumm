"""The production loop of a replica-exchange run: launch or resume, checkpoint, check, record.

    from plumm import production

    def build(rank, append):          # the replica of this MPI rank: (Simulation, driving bias or None)
        ...                           # reporters write below the run directory and append when ``append``

    production.rehearse(build, "run", checkpoint_interval=10_000, **options)   # a kill and a resume, checked
    production.run(build, "run", steps=125_000_000, checkpoint_interval=1_000_000, **options)

Launch with one MPI rank per replica; every rank makes the same calls. ``run`` is the loop that the tests drive,
so a production run does not depend on a script of its own:

- a directory with a complete checkpoint is resumed (its outputs rolled back to the checkpoint), any other
  must be new;
- ``manifest.json`` records, for every launch, the steps it covered and the code that ran them
  (plumm.provenance.code_identity); data written by code without a result-affecting fix is not extended;
- after every checkpoint the run doctor (plumm.doctor) reads what was written, and a broken invariant stops the
  run there with RunCheckError instead of at the end of the allocation.
"""
import builtins
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import tempfile
import traceback

from .doctor import Doctor, Report, RunCheckError, check_checkpoint, check_run
from .mpi import MPIReplicaExchange
from . import provenance
from .provenance import KnownBadCodeError, code_identity, missing_fixes
from .replica_exchange import _resolve_trajectory_interval

MANIFEST = "manifest.json"


def _root(comm, function):
    """``function()`` on rank 0; every rank gets its value, or raises its error."""
    result = None
    if comm.Get_rank() == 0:
        try:
            result = (None, function())
        except (FileExistsError, ValueError) as error:  # the caller's mistake: raised as it is on every rank
            result = (type(error).__name__, str(error))
        except BaseException:
            result = ("RuntimeError", "MPI rank 0 failed:\n"+traceback.format_exc())
    error, value = comm.bcast(result, root=0)
    if error is not None:
        raise getattr(builtins, error)(value)
    return value


def _everywhere(comm, function):
    """``function()`` on every rank; all ranks raise if one fails."""
    value = error = None
    try:
        value = function()
    except BaseException:
        error = traceback.format_exc()
    errors = [e for e in comm.allgather(error) if e]
    if errors:
        raise RuntimeError("MPI replica setup failed:\n"+"\n".join(errors))
    return value


def read_manifest(directory):
    """The manifest of a run directory (None if it has none): ``settings`` and ``segments``, one per launch, each
    with start_step, end_step (its last checkpoint), started, host, platform and code."""
    path = Path(directory)/MANIFEST
    return json.loads(path.read_text()) if path.is_file() else None


def _write_manifest(directory, manifest):
    fd, temporary = tempfile.mkstemp(dir=directory, prefix=MANIFEST+".")
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(json.dumps(manifest, indent=1)+"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, Path(directory)/MANIFEST)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def known_bad(directory):
    """The fixes (plumm.provenance.FIXES) missing from the code that wrote a run directory's data: those absent
    from any of its launches. A directory without a manifest lacks them all."""
    manifest = read_manifest(directory)
    if manifest is None:
        return list(provenance.FIXES)
    missing = {fix.name for segment in manifest["segments"] for fix in missing_fixes(segment.get("code"))}
    return [fix for fix in provenance.FIXES if fix.name in missing]


def _examine(doctor, directory):
    report = doctor.update()
    return Report(report.directory, report.findings+check_checkpoint(directory), report.summary)


def run(build, directory, *, steps, checkpoint_interval, temperature, exchange_interval, seed,
        bias_order="consistent", trajectory_interval=None, comm=None, check=True, accept=(),
        stop_after=None, overrun=0, log=print):
    """Run replica exchange in ``directory`` to ``steps`` steps per replica, or resume it to there.

    ``build(rank, append)`` returns this rank's (Simulation, bias): the same Systems, biases and settings at
    every launch, with every output below ``directory`` (a bias's in ``directory``/rank) and reporters that
    append when ``append``. ``temperature``, ``exchange_interval``, ``seed``, ``bias_order`` and
    ``trajectory_interval`` are those of MPIReplicaExchange and must not change between launches (``None``
    writes ``{rank}/trajectory.xtc`` every ``exchange_interval`` steps, skipping replicas that already have an
    ``XTCReporter`` or ``DCDReporter``; pass a positive integer for a custom stride, or ``0``/``False`` to
    disable). A complete checkpoint (save_bundle) is written every ``checkpoint_interval`` steps and at the end.

    ``check``: read the directory with the run doctor before a resume and after every checkpoint, and raise
    RunCheckError on an error (warnings go to ``log``). ``accept``: names of plumm.provenance.FIXES whose
    absence from the code that wrote the directory is acceptable; otherwise a resume raises KnownBadCodeError.
    ``stop_after``: return after this many checkpoints of this launch; with ``overrun``, integrate that many more
    steps first, without a checkpoint, which leaves the files as a run killed mid-chunk does (see rehearse).

    Returns a dict: step, seconds, attempts, acceptance, mean_probability and report (the doctor's last Report,
    on every rank; None without ``check``).
    """
    if comm is None:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    for name, value in dict(steps=steps, checkpoint_interval=checkpoint_interval).items():
        if isinstance(value, bool) or int(value) != value or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    base = Path(directory).resolve()
    options = dict(temperature=temperature, exchange_interval=exchange_interval, seed=seed,
                   bias_order=bias_order, trajectory_interval=trajectory_interval)
    settings = dict(replicas=size, temperature=float(temperature), exchange_interval=int(exchange_interval),
                    seed=int(seed), bias_order=bias_order)
    if trajectory_interval is not None:
        resolved_traj, _ = _resolve_trajectory_interval(trajectory_interval, int(exchange_interval))
        settings["trajectory_interval"] = resolved_traj
    accept = set(accept)

    def prepare():
        manifest = read_manifest(base)
        if not any((base/name/"run.json").is_file() for name in ("checkpoint", "checkpoint.old")):
            if manifest is not None or (base/"EXCHANGES").exists():
                raise FileExistsError(f"{base} holds a run without a complete checkpoint; start in a new directory")
            base.mkdir(parents=True, exist_ok=True)
            return False, None, []
        if manifest is not None and manifest["settings"] != settings:
            raise ValueError(f"{base} was run with {manifest['settings']}, this launch asks for {settings}")
        return True, manifest, [fix.name for fix in known_bad(base) if fix.name not in accept]

    resume, manifest, bad = _root(comm, prepare)
    if bad:
        raise KnownBadCodeError(base, [fix for fix in provenance.FIXES if fix.name in bad])
    if resume:
        saved = MPIReplicaExchange.restore_outputs(base, comm)
        if check:
            report = _root(comm, lambda: check_run(base))
            if report.errors:
                raise RunCheckError(report)
    manifest = manifest or dict(version=1, settings=settings, segments=[])
    simulation, bias = _everywhere(comm, lambda: build(rank, resume))
    sampler = MPIReplicaExchange(simulation, bias, output_dir=base, comm=comm, **options)
    report = None
    try:
        if resume:
            checkpoint = base/"checkpoint"
            sampler.load_checkpoint([checkpoint/f"replica-{r}.zip" for r in range(size)], checkpoint/"exchange.zip")
            sampler.elapsed_seconds = saved["seconds"]
        current = simulation.currentStep
        if current > steps:
            raise ValueError(f"{base} is at step {current}, beyond steps={steps}")
        platform = simulation.context.getPlatform()
        segment = dict(start_step=current, end_step=current, host=socket.gethostname(), platform=platform.getName(),
                       started=datetime.now(timezone.utc).isoformat(timespec="seconds"), code=code_identity())
        for earlier in manifest["segments"]:  # resumed from checkpoint.old: a step before the last one recorded
            earlier["end_step"] = min(earlier["end_step"], current)
        manifest["segments"] = [s for s in manifest["segments"] if s["end_step"] > s["start_step"]]+[segment]
        doctor = Doctor(base) if check and rank == 0 else None
        written = 0

        def record():
            segment["end_step"] = current
            manifest["seconds"] = sampler.elapsed_seconds
            _write_manifest(base, manifest)
            return None if doctor is None else _examine(doctor, base)

        while current < steps and (stop_after is None or written < stop_after):
            chunk = min(checkpoint_interval-current % checkpoint_interval, steps-current)
            sampler.extend(chunk)
            current += chunk
            written += 1
            report = _root(comm, record)
            if rank == 0 and log is not None:
                log(f"Checkpoint at step {current} of {steps} ({sampler.elapsed_seconds:.0f} s)")
                for finding in () if report is None else report.warnings:
                    log(str(finding))
            if report is not None and report.errors:
                raise RunCheckError(report)
        if overrun and current < steps:
            sampler.step(overrun)
        return dict(step=current, seconds=sampler.elapsed_seconds, attempts=list(sampler.attempts),
                    acceptance=sampler.acceptance, mean_probability=sampler.mean_probability, report=report)
    finally:
        for reporter in simulation.reporters:
            finish = getattr(reporter, "close", None) or getattr(reporter, "flush", None)
            if callable(finish):
                finish()
        if not sampler._failed:
            sampler.close()


def rehearse(build, directory, *, checkpoint_interval, **options):
    """A staged launch: the first three checkpoints of a run, with a kill and a resume between them.

    Runs to the first checkpoint and half an interval beyond it, drops the replicas there as a kill would, and
    resumes in new Contexts (outputs rolled back to the checkpoint) to three intervals, with the doctor reading
    the directory at every checkpoint: a restore that loses state, or an exchange that corrupts a bias, shows in
    minutes. ``options`` are run's. The directory is a valid run: ``run`` on it continues from the rehearsal.
    """
    steps = 3*checkpoint_interval
    run(build, directory, steps=steps, checkpoint_interval=checkpoint_interval, stop_after=1,
        overrun=checkpoint_interval//2, **options)
    return run(build, directory, steps=steps, checkpoint_interval=checkpoint_interval, **options)
